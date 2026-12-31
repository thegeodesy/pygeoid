from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile

import pytest

from pygeoid.io._coefficient_offsets import _line_offsets, _token_spans
from pygeoid.io._coefficient_stream import _coefficient_stream


@pytest.mark.parametrize("archive", [False, True])
def test_lossless(tmp_path, archive):
    data = b"preamble\xa0text\r\n\r\n# unknown\tkey\n gfc 00 01 -1D-9999 0"
    path = tmp_path / "input"
    member = "nested/content.gfc" if archive else None
    if archive:
        with ZipFile(path, "w") as z:
            z.writestr(member, data)
    else:
        path.write_bytes(data)
    with _coefficient_stream(
        path, member=member, source_limit=4096, content_limit=4096
    ) as (stream, source, content, selected):
        rows = list(_line_offsets(stream, line_limit=40))
        assert b"".join(row[0] for row in rows) == data
        assert [r[1:] for r in rows] == [(0, 15), (15, 17), (17, 31), (31, len(data))]
        for raw, lo, hi in rows:
            assert raw == data[lo:hi]
            for token, a, b in _token_spans(raw, lo):
                assert token == data[a:b]
        assert list(_token_spans(rows[0][0], 0)) == [
            (b"preamble", 0, 8),
            (b"text", 9, 13),
        ]
        assert content == sha256(data).hexdigest()
        assert source == sha256(path.read_bytes()).hexdigest()
        assert selected == member


def test_budget():
    stream = BytesIO(b"x" * 1000000)
    with pytest.raises(ValueError, match="byte 0"):
        next(_line_offsets(stream, line_limit=32))
    assert stream.tell() == 33
    assert list(_line_offsets(BytesIO(b"x\n"), line_limit=2)) == [(b"x\n", 0, 2)]
