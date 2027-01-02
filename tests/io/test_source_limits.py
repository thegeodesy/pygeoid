"""Exercise the opt-in reader against literal expanded byte counts."""

import gzip
from hashlib import sha256
from io import BytesIO, StringIO
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from pygeoid.io._coefficient_stream import _copy
from pygeoid.io._icgem import _lines
from pygeoid.io._source_limits import _SourceLimitReader


class Counted(BytesIO):
    """Observe each request and returned byte, including the EOF probe."""

    def __init__(self, data, *, short=None):
        super().__init__(data)
        self.requests = []
        self.delivered = 0
        self.short = short

    def read(self, size=-1):
        self.requests.append(("read", size))
        result = super().read(min(size, self.short) if self.short else size)
        self.delivered += len(result)
        return result

    def readline(self, size=-1):
        self.requests.append(("line", size))
        result = super().readline(min(size, self.short) if self.short else size)
        self.delivered += len(result)
        return result


def test_exact_limit_and_empty_requests():
    source = Counted(b"prefixabcdef")
    source.seek(6)
    reader = _SourceLimitReader(source, byte_limit=6)
    assert reader.read(0) == reader.readline(0) == b""
    assert source.requests == []
    assert reader.read(2) == b"ab"
    assert reader.readline(4) == b"cdef"
    assert reader.remaining == 0
    assert source.tell() == 12
    assert reader.read(0) == reader.readline(0) == b""
    assert source.requests == [("read", 2), ("line", 4)]
    assert reader.read() == reader.readline() == b""
    assert source.requests[-2:] == [("read", 1), ("line", 1)]
    assert source.delivered == 6


@pytest.mark.parametrize("method", ["read", "readline"])
@pytest.mark.parametrize("size", [-1, 20])
def test_overflow_consumes_only_one_extra_byte(method, size):
    source = Counted(b"abcdefghij")
    reader = _SourceLimitReader(source, byte_limit=5)
    assert reader.read(3) == b"abc"
    with pytest.raises(ValueError, match="budget exceeded"):
        getattr(reader, method)(size)
    assert reader.remaining == 0
    assert source.tell() == source.delivered == 6
    assert source.requests[-1][1] == 3
    assert not source.closed
    before = list(source.requests)
    assert reader.read(0) == reader.readline(0) == b""
    with pytest.raises(ValueError, match="budget exceeded"):
        reader.read(1)
    with pytest.raises(ValueError, match="budget exceeded"):
        reader.readline()
    assert source.requests == before


@pytest.mark.parametrize("data", [b"", b"x"])
def test_zero_budget(data):
    source = Counted(data)
    reader = _SourceLimitReader(source, byte_limit=0)
    assert reader.read(0) == reader.readline(0) == b""
    assert source.requests == []
    if data:
        with pytest.raises(ValueError):
            reader.read()
    else:
        assert reader.read() == b""
    assert source.requests == [("read", 1)]
    assert source.tell() == len(data)


@pytest.mark.parametrize("method", ["read", "readline"])
@pytest.mark.parametrize("delta", [-1, 0, 1])
def test_chunk_crossings_and_inclusive_boundary(method, delta):
    data = b"x" * (65536 * 2 + 7) + b"\n"
    source = Counted(data)
    limit = len(data) + delta
    reader = _SourceLimitReader(source, byte_limit=limit)
    if delta < 0:
        with pytest.raises(ValueError):
            getattr(reader, method)()
        assert reader.remaining == 0
    else:
        assert getattr(reader, method)() == data
        assert reader.read(1) == b""
        assert reader.remaining == delta
    assert source.delivered == len(data)
    requests = [request for _, request in source.requests]
    assert requests[:2] == [65536, 65536]
    assert all(0 < request <= 65536 for request in requests)


def test_partial_underlying_reads_and_line_iteration():
    data = b"alpha\r\nbeta\n\ngamma"
    source = Counted(data, short=2)
    reader = _SourceLimitReader(source, byte_limit=len(data))
    assert reader.readline(3) == b"alp"
    assert reader.readline() == b"ha\r\n"
    assert reader.read(4) == b"beta"
    assert list(reader) == [b"\n", b"\n", b"gamma"]
    assert reader.remaining == 0
    assert source.delivered == len(data)


@pytest.mark.parametrize("method", ["read", "readline"])
def test_early_eof_leaves_unused_allowance(method):
    source = Counted(b"short", short=2)
    reader = _SourceLimitReader(source, byte_limit=20)
    assert getattr(reader, method)(15) == b"short"
    assert reader.remaining == 15
    assert reader.read(1) == b""
    assert not source.closed


@pytest.mark.parametrize("limit", [-1, True, 1.0, "1", None])
def test_invalid_budget(limit):
    source = Counted(b"abc")
    with pytest.raises(ValueError, match="integer byte limit"):
        _SourceLimitReader(source, byte_limit=limit)
    assert source.requests == []
    assert not source.closed


def test_invalid_size_and_text_stream():
    source = Counted(b"abc")
    reader = _SourceLimitReader(source, byte_limit=3)
    with pytest.raises(TypeError):
        reader.read(1.5)
    assert source.requests == []
    text = StringIO("abc")
    reader = _SourceLimitReader(text, byte_limit=3)
    with pytest.raises(TypeError, match="binary"):
        reader.read(1)
    assert not text.closed
    with pytest.raises(ValueError, match="stream invalid"):
        reader.read(1)


def test_context_and_failure_leave_caller_handle_open():
    source = Counted(b"abc")
    with _SourceLimitReader(source, byte_limit=3) as reader:
        assert reader.read(1) == b"a"
    assert reader.closed and not source.closed
    with pytest.raises(ValueError, match="closed"):
        reader.read(0)
    assert source.read() == b"bc"

    source = Counted(b"abc")
    with pytest.raises(ValueError, match="budget exceeded"):
        with _SourceLimitReader(source, byte_limit=1) as reader:
            reader.readline()
    assert reader.closed and not source.closed and source.tell() == 2
    assert source.read() == b"c"


@pytest.mark.parametrize("compression", ["gzip", "zip"])
def test_compressed_expansion_budget(compression):
    expanded = b"gfc 0 0 1 0\n" * 20000
    if compression == "gzip":
        raw = BytesIO(gzip.compress(expanded))
        owner = gzip.GzipFile(fileobj=raw)
        stream = owner
    else:
        raw = BytesIO()
        with ZipFile(raw, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("coefficient", expanded)
        owner = ZipFile(raw)
        stream = owner.open("coefficient")
    try:
        assert len(raw.getvalue()) < 70000 < len(expanded)
        with _SourceLimitReader(stream, byte_limit=70000) as reader:
            assert reader.read(65536) == expanded[:65536]
            with pytest.raises(ValueError, match="budget exceeded"):
                reader.read()
        assert not stream.closed
        assert stream.tell() == 70001
        assert stream.read(10) == expanded[70001:70011]
    finally:
        stream.close()
        owner.close()
    assert not raw.closed


def test_existing_coefficient_consumers():
    raw = b"\nmodelname Test\r\ngfc 0 0 1 0"
    reader = _SourceLimitReader(BytesIO(raw), byte_limit=len(raw))
    assert [(n, tokens) for n, tokens, _ in _lines(reader)] == [
        (2, ["modelname", "Test"]),
        (3, ["gfc", "0", "0", "1", "0"]),
    ]
    reader = _SourceLimitReader(BytesIO(raw), byte_limit=len(raw))
    destination = BytesIO()
    assert _copy(reader, destination, 1000) == (sha256(raw).hexdigest(), len(raw))
    assert destination.read() == raw
    reader = _SourceLimitReader(BytesIO(raw), byte_limit=len(raw) - 1)
    with pytest.raises(ValueError, match="budget exceeded"):
        list(_lines(reader))


def test_broken_stream_cannot_bypass_budget():
    class Broken:
        def read(self, size):
            return b"x" * (size + 1)

    reader = _SourceLimitReader(Broken(), byte_limit=5)
    with pytest.raises(ValueError, match="requested"):
        reader.read(1)
    with pytest.raises(ValueError, match="stream invalid"):
        reader.read(1)

    class Failed:
        def read(self, size):
            raise OSError("decoder failure")

    reader = _SourceLimitReader(Failed(), byte_limit=5)
    with pytest.raises(OSError, match="decoder failure"):
        reader.read(1)
    with pytest.raises(ValueError, match="stream invalid"):
        reader.read(1)
