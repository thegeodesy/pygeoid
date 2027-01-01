from hashlib import sha256
from zipfile import ZipFile

import pytest

from pygeoid.io._coefficient_replay import _coefficient_replay


def test_replay(tmp_path):
    raw = b"unknown\t\r\n\xff comment"
    a = tmp_path / "x.gfc"
    a.write_bytes(raw)
    digest = sha256(raw).hexdigest()
    z = tmp_path / "z.zip"
    kw = dict(
        source_sha256=digest,
        content_sha256=digest,
        source_limit=1000,
        content_limit=1000,
    )
    _coefficient_replay(a, z, member="dir/x.gfc", **kw)
    with ZipFile(z) as f:
        assert f.read("dir/x.gfc") == raw
    b = tmp_path / "b.gfc"
    _coefficient_replay(
        z,
        b,
        source_member="dir/x.gfc",
        **(kw | {"source_sha256": sha256(z.read_bytes()).hexdigest()}),
    )
    assert b.read_bytes() == raw
    with pytest.raises(ValueError, match="different"):
        _coefficient_replay(a, a, overwrite=True, **kw)
    with pytest.raises(ValueError, match="digest"):
        _coefficient_replay(a, b, overwrite=True, **(kw | {"content_sha256": "0" * 64}))
    assert b.read_bytes() == raw
