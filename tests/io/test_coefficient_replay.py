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


def test_exact_archive(tmp_path, monkeypatch):
    from pygeoid.io import _coefficient_replay as replay

    raw = b"unrecognised\t\xff\r\n\r\n"
    source = tmp_path / "observations.bin"
    output = tmp_path / "copy.zip"
    with ZipFile(source, "w") as archive:
        archive.comment = b"original archive comment"
        archive.writestr("coefficients.gfc", raw)
        archive.writestr("context", b"x" * 100000)
    encoded = source.read_bytes()
    options = dict(
        source_sha256=sha256(encoded).hexdigest(),
        content_sha256=sha256(raw).hexdigest(),
        source_member="coefficients.gfc",
        source_limit=len(encoded),
        content_limit=len(raw),
        exact_archive=True,
    )
    _coefficient_replay(source, output, **options)
    assert output.read_bytes() == encoded
    with pytest.raises(FileExistsError):
        _coefficient_replay(source, output, **options)
    output.write_bytes(b"previous")
    for change in (
        dict(source_sha256="0" * 64),
        dict(content_sha256="0" * 64),
        dict(source_member=None),
        dict(source_limit=len(encoded) - 1),
        dict(content_limit=len(raw) - 1),
        dict(member="other.gfc"),
        dict(format="icgem"),
        dict(exact_archive=1),
    ):
        with pytest.raises(ValueError):
            _coefficient_replay(source, output, overwrite=True, **(options | change))
        assert output.read_bytes() == b"previous"

    alias = tmp_path / "alias.zip"
    alias.hardlink_to(source)
    with pytest.raises(ValueError, match="different"):
        _coefficient_replay(source, alias, overwrite=True, **options)
    with pytest.raises(ValueError):
        _coefficient_replay(source, tmp_path / "plain.gfc", **options)

    # Replacing the original after digest verification cannot alter the copy.
    publish = replay._publish_output

    def swap(path, producer, *, replace):
        source.write_bytes(b"changed")
        publish(path, producer, replace=replace)

    monkeypatch.setattr(replay, "_publish_output", swap)
    _coefficient_replay(source, output, overwrite=True, **options)
    assert output.read_bytes() == encoded
