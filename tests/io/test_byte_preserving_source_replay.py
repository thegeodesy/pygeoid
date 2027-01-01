"""Independent byte-level controls; never interpret malformed coefficients."""

from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import pytest

from pygeoid.io import _coefficient_replay as replay_module
from pygeoid.io._record_index import _section_records
from pygeoid.io._source_copy import SourceCopy

GRAVITY = (
    b"comment\xff\r\nbegin_of_head\n"
    b"modelname\tSynthetic\r\nend_of_head\n"
    b"gfc 0 0 1D-99999 -0.000E+000\r\n"
    b"gfct 2 0 1E+99999 invalid\n"
    b"trnd 2 0 1 0\r\ndot 2 0 1 0\n"
    b"asin 2 0 1 0 1\r\nacos 2 0 1 0 1\n"
    b"unknown\t\xff\r\nfinal token"
)
TIDE = (
    b"begin_of_head\r\nproduct_type ocean_tides\nend_of_head\r\n"
    b"lovnr 2 -3D-9999\nocs 2 1 pro 001.002 1E+99999 invalid\r\n"
    b"acs 2 1 pro 001.002 -0 0\nccs 2 1 pro 001.002 2 3\r\n"
    b"oap 2 1 pro 001.002\n"
    b"aap 2 1 pro 001.002\r\ncap 2 1 pro 001.002\n"
    b"comment\t\xff"
)
LIMITS = dict(
    source_limit=100_000, content_limit=100_000, line_limit=1000, index_limit=1000
)


def source_for(tmp_path, raw, archive):
    path = tmp_path / ("original.zip" if archive else "original.bin")
    member = "directory/data" if archive else None
    if archive:
        with ZipFile(path, "w") as z:
            info = ZipInfo(member, (2000, 1, 1, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            z.writestr(info, raw)
            z.writestr("context.bin", b"other\x00\xff")
            z.comment = b"not interpreted"
    else:
        path.write_bytes(raw)
    return path, member


@pytest.mark.parametrize(
    "raw,keys",
    [
        (GRAVITY, (b"gfc", b"gfct", b"trnd", b"dot", b"asin", b"acos")),
        (TIDE, (b"lovnr", b"ocs", b"acs", b"ccs", b"oap", b"aap", b"cap")),
    ],
)
@pytest.mark.parametrize("archive", [False, True])
def test_source_copy_all_records(tmp_path, raw, keys, archive):
    source, member = source_for(tmp_path, raw, archive)
    original = source.read_bytes()
    copy = SourceCopy(source, member=member, **LIMITS)
    assert copy.source_sha256 == sha256(original).hexdigest()
    assert copy.content_sha256 == sha256(raw).hexdigest()
    assert copy.member == member
    assert copy.line_count == len(raw.splitlines(keepends=True))
    with copy.open() as idx:
        assert b"".join(idx.line(i).raw for i in range(len(idx))) == raw
        assert (
            tuple(k for _, _, k, _ in _section_records(idx, section="record")) == keys
        )
        for i in range(len(idx)):
            line = idx.line(i)
            assert raw[line.start : line.end] == line.raw
            for token, lo, hi in line.tokens():
                assert raw[lo:hi] == token
    with pytest.raises(ValueError, match="closed"):
        idx.line(0)
    plain = tmp_path / "copy.gfc"
    expected = copy.source_sha256, copy.content_sha256, member
    assert copy.replay(plain) == expected
    assert plain.read_bytes() == raw
    # Explicitly encode only the selected member in a new ZIP.
    selected = tmp_path / "selected.zip"
    assert copy.replay(selected, member="selected.gfc") == expected
    with ZipFile(selected) as z:
        assert z.namelist() == ["selected.gfc"]
        assert z.read("selected.gfc") == raw
    assert source.read_bytes() == original
    if archive:
        exact = tmp_path / "exact.zip"
        assert copy.replay(exact, exact_archive=True) == expected
        assert exact.read_bytes() == original
        with ZipFile(exact) as z:
            assert z.read("context.bin") == b"other\x00\xff"
            assert z.comment == b"not interpreted"


def test_changed_source_and_snapshot(tmp_path):
    source, member = source_for(tmp_path, GRAVITY, True)
    copy = SourceCopy(source, member=member, **LIMITS)
    good = tmp_path / "good.gfc"
    copy.replay(good)
    with copy.open() as index:
        replacement = tmp_path / "replacement.zip"
        with ZipFile(replacement, "w") as z:
            # Even unchanged selected bytes must not silently accept a
            # different container, other member or archive metadata.
            z.writestr(member, GRAVITY)
            z.writestr("context.bin", b"changed")
        replacement.replace(source)
        assert b"".join(index.line(i).raw for i in range(len(index))) == GRAVITY
    with pytest.raises(ValueError, match="digest"):
        with copy.open():
            pass
    with pytest.raises(ValueError, match="digest"):
        copy.replay(good, overwrite=True)
    assert good.read_bytes() == GRAVITY
    source.unlink()
    with pytest.raises(FileNotFoundError):
        copy.replay(good, overwrite=True)
    assert good.read_bytes() == GRAVITY

    plain, _ = source_for(tmp_path, TIDE, False)
    pinned = SourceCopy(plain, **LIMITS)
    plain.write_bytes(TIDE[:-1] + b"X")  # same size, different byte
    with pytest.raises(ValueError, match="digest"):
        with pinned.open():
            pass
    with pytest.raises(ValueError, match="digest"):
        pinned.replay(good, overwrite=True)
    assert good.read_bytes() == GRAVITY


@pytest.mark.parametrize("exact", [False, True])
def test_short_write_preserves_output(tmp_path, monkeypatch, exact):
    source, member = source_for(tmp_path, TIDE, True)
    copy = SourceCopy(source, member=member, **LIMITS)
    output = tmp_path / ("output.zip" if exact else "output.gfc")
    copy.replay(output, exact_archive=exact)
    previous = output.read_bytes()
    publish = "_publish_output" if exact else "_write_model_output"
    original = getattr(replay_module, publish)

    def inject(path, producer, **kwargs):
        def broken(out):
            class Short:
                def write(self, data):
                    return out.write(data[:1])

            producer(Short())

        # Real publication stages the short write and must discard it.
        return original(path, broken, **kwargs)

    monkeypatch.setattr(replay_module, publish, inject)
    with pytest.raises(OSError, match="Short"):
        copy.replay(output, exact_archive=exact, overwrite=True)
    assert output.read_bytes() == previous
    assert not tuple(tmp_path.glob(".model-*"))


def test_digest_during_production_and_boundaries(tmp_path, monkeypatch):
    source, _ = source_for(tmp_path, GRAVITY, False)
    copy = SourceCopy(source, **LIMITS)
    output = tmp_path / "output.gfc"
    copy.replay(output)
    with pytest.raises(FileExistsError):
        copy.replay(output)
    with pytest.raises(ValueError, match="different"):
        copy.replay(source, format="icgem", overwrite=True)
    with pytest.raises(ValueError, match="Line size"):
        SourceCopy(source, **(LIMITS | {"line_limit": 1}))
    with pytest.raises(ValueError, match="index budget"):
        SourceCopy(source, **(LIMITS | {"index_limit": 8}))

    @contextmanager
    def truncated(*args, **kwargs):
        # Emulate a staged stream that changed or truncated after its
        # verification; report the original digest as the stream contract.
        with BytesIO(GRAVITY[:-1]) as stream:
            yield stream, copy.source_sha256, copy.content_sha256, None

    monkeypatch.setattr(replay_module, "_coefficient_stream", truncated)
    with pytest.raises(ValueError, match="stream digest"):
        copy.replay(output, overwrite=True)
    assert output.read_bytes() == GRAVITY
    assert not tuple(tmp_path.glob(".model-*"))
