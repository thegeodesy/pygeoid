from hashlib import sha256
from zipfile import ZipFile

import pytest

from pygeoid.io._record_index import _record_index


@pytest.mark.parametrize("archive", [False, True])
def test_index(tmp_path, archive):
    raw = b"preamble\r\n\r\nunknown\xa0key\t001\ngfc 0 0 1D-9999 0"
    path = tmp_path / "data"
    member = "dir/model" if archive else None
    if archive:
        with ZipFile(path, "w") as z:
            z.writestr(member, raw)
    else:
        path.write_bytes(raw)
    source = sha256(path.read_bytes()).hexdigest()
    kw = dict(
        member=member,
        source_limit=1000,
        content_limit=1000,
        line_limit=50,
        index_limit=40,
    )
    with _record_index(path, **kw) as idx:
        assert (
            idx.source_digest == source
            and idx.content_digest == sha256(raw).hexdigest()
        )
        assert len(idx) == 4
        assert idx.line(1) == (b"\r\n", 10, 12)
        assert list(idx.line(2).tokens()) == [
            (b"unknown", 12, 19),
            (b"key", 20, 23),
            (b"001", 24, 27),
        ]
        assert idx.line(3).raw.endswith(b"1D-9999 0")
        replacement = tmp_path / "replacement"
        if archive:
            with ZipFile(replacement, "w") as z:
                z.writestr(member, b"new")
        else:
            replacement.write_bytes(b"new")
        replacement.replace(path)
        assert b"".join(idx.line(i).raw for i in range(len(idx))) == raw
        with pytest.raises(IndexError):
            idx.line(-1)
    with pytest.raises(ValueError, match="closed"):
        idx.line(0)
    with _record_index(path, **kw) as new:
        assert new.content_digest == sha256(b"new").hexdigest()
        assert new.source_digest != source
    with pytest.raises(ValueError, match="budget"):
        with _record_index(path, **(kw | {"index_limit": 8})):
            pass
