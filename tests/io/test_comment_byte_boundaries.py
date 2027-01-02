"""Preserve exact comment bytes across snapshot and publication read boundaries."""

from hashlib import sha256
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from pygeoid.io import read_icgem
from pygeoid.io._source_copy import SourceCopy

CHUNK = 65536
HEADER = (
    b"begin_of_head\r\nformat icgem1.0\r\nmodelname Synthetic\r\n"
    b"product_type gravity_field\r\nearth_gravity_constant 4\r\nradius 2\r\n"
    b"max_degree 0\r\nerrors no\r\nnorm fully_normalized\r\n"
    b"tide_system zero_tide\r\nend_of_head\r\n"
)
UTF8 = "é".encode()


def _pad_to(raw, offset):
    # Short physical comment lines even though the snapshot spans several
    # 64 KiB reads; neither line budget nor parser line length is exceeded.
    line = b"# " + b"." * 997 + b"\n"
    count = (offset - len(raw) - 2) // len(line)
    raw += line * count
    return raw + b"# " + b"." * (offset - len(raw) - 2)


def _raw(coefficient=b"1D0"):
    # The leading UTF-8 byte is the last byte of the first read. CR is
    # the last byte of the second read, LF starts the next read.
    first = _pad_to(b"", CHUNK - 1) + UTF8 + b" preamble\r\n"
    second = _pad_to(first, 2 * CHUNK - 1) + b"\r\n"
    return (
        second
        + HEADER
        + b"gfc 0 0 "
        + coefficient
        + b" -0.0 "
        + "comment météo".encode()
        + b"\r\n"
        + "# final 東京".encode()
    )


def _source(tmp_path, raw, archive):
    path = tmp_path / ("source.zip" if archive else "source.gfc")
    member = "nested/source.gfc" if archive else None
    if archive:
        with ZipFile(path, "w", compression=ZIP_DEFLATED) as z:
            z.writestr(member, raw)
            z.writestr("unselected.txt", b"unselected")
    else:
        path.write_bytes(raw)
    # Explicit budgets are larger than current content but still bounded.
    pinned = SourceCopy(
        path,
        member=member,
        source_limit=3 * CHUNK,
        content_limit=3 * CHUNK,
        line_limit=2048,
        index_limit=4096,
    )
    return path, member, pinned


@pytest.mark.parametrize("archive", [False, True])
def test_multibyte_and_crlf_split_at_native_read_boundaries(tmp_path, archive):
    raw = _raw()
    assert raw[CHUNK - 1 : CHUNK + 1] == b"\xc3\xa9"
    assert raw[2 * CHUNK - 1 : 2 * CHUNK + 1] == b"\r\n"
    assert raw[-1] != 10  # terminal unterminated physical comment
    path, member, pinned = _source(tmp_path, raw, archive)
    original = path.read_bytes()
    assert pinned.source_sha256 == sha256(original).hexdigest()
    assert pinned.content_sha256 == sha256(raw).hexdigest()
    # Independent LF-based physical line and half-open byte-span oracle.
    lines = raw.split(b"\n")
    expected = [line + b"\n" for line in lines[:-1]] + [lines[-1]]
    with pinned.open() as index:
        assert len(index) == len(expected) == pinned.line_count
        offset = 0
        for i, line in enumerate(expected):
            record = index.line(i)
            assert (record.raw, record.start, record.end) == (
                line,
                offset,
                offset + len(line),
            )
            if record.start <= CHUNK - 1 < record.end:
                token = next((t for t in record.tokens() if UTF8 in t[0]), None)
                assert token is not None and token[2] == CHUNK + 1
                assert raw[token[1] : token[2]] == token[0]
            offset += len(line)
        assert offset == len(raw)
    output = tmp_path / "replayed.gfc"
    assert pinned.replay(output) == (
        sha256(original).hexdigest(),
        sha256(raw).hexdigest(),
        member,
    )
    assert output.read_bytes() == raw and path.read_bytes() == original
    # Reading valid ASCII numerical fields must not reject the non-ASCII
    # comments. This is separate from replay, which never interprets them.
    model = read_icgem(output)
    assert model.coefficients.cosine.tolist() == [1.0]
    assert model.coefficients.sine.tolist() == [0.0]
    assert not model.errors


@pytest.mark.parametrize("token", ["１", "1é", "−1"])
def test_comment_bytes_allowed_but_nonascii_numeric_token_rejected(tmp_path, token):
    raw = _raw(token.encode("utf-8"))
    path, _, pinned = _source(tmp_path, raw, False)
    out = tmp_path / "replayed.gfc"
    pinned.replay(out)
    assert out.read_bytes() == raw and path.read_bytes() == raw
    # A lossless copy is allowed even for a scientifically invalid token.
    # The numerical reader must refuse it rather than normalise it.
    with pytest.raises(ValueError, match=r"Line \d+, token 4"):
        read_icgem(out)
    assert out.read_bytes() == raw


@pytest.mark.parametrize("cut", [CHUNK, 2 * CHUNK])
def test_truncated_pinned_source_cannot_replace_saved_output(tmp_path, cut):
    raw = _raw()
    path, _, pinned = _source(tmp_path, raw, False)
    out = tmp_path / "replayed.gfc"
    pinned.replay(out)
    previous = out.read_bytes()
    inode = out.stat().st_ino
    truncated = raw[:cut]
    # Deliberately truncate immediately after an incomplete UTF-8 sequence
    # or CR, without touching the already published destination.
    assert truncated[-1:] == (b"\xc3" if cut == CHUNK else b"\r")
    path.write_bytes(truncated)
    with pytest.raises(ValueError, match="digest"):
        with pinned.open():
            pass
    with pytest.raises(ValueError, match="digest"):
        pinned.replay(out, overwrite=True)
    assert path.read_bytes() == truncated
    assert out.read_bytes() == previous == raw and out.stat().st_ino == inode
    assert not list(tmp_path.glob(".model-*"))
