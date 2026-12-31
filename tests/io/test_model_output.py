import pytest

from pygeoid.io._coefficient_stream import _coefficient_stream
from pygeoid.io._model_output import _write_model_output


def test_atomic(tmp_path):
    path = tmp_path / "x.gfc"
    _write_model_output(path, lambda f: f.write(b"old"))
    with pytest.raises(FileExistsError):
        _write_model_output(path, lambda f: f.write(b"new"))

    def fail(f):
        f.write(b"partial")
        raise RuntimeError("failure")

    with pytest.raises(RuntimeError):
        _write_model_output(path, fail, replace=True)
    assert path.read_bytes() == b"old"

    def race(f):
        f.write(b"first")
        other.write_bytes(b"second")

    other = tmp_path / "race.gfc"
    with pytest.raises(FileExistsError):
        _write_model_output(other, race)
    assert other.read_bytes() == b"second"
    _write_model_output(path, lambda f: f.write(b"new"), replace=True)
    assert path.read_bytes() == b"new"
    archive = tmp_path / "x.zip"
    with pytest.raises(ValueError):
        _write_model_output(archive, lambda f: f.write(b"x"), member="../a.gfc")
    assert not archive.exists()
    _write_model_output(archive, lambda f: f.write(b"exact"), member="nested/a.gfc")
    with _coefficient_stream(
        archive, member="nested/a.gfc", source_limit=1000, content_limit=1000
    ) as (stream, *_):
        assert stream.read() == b"exact"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["race.gfc", "x.gfc", "x.zip"]


def test_close_before_cleanup(tmp_path, monkeypatch):
    path = tmp_path / "x.gfc"
    stage = []
    unlink = type(path).unlink

    def fail(stream):
        stage.append(stream)
        raise RuntimeError("failure")

    def check_closed(file, **kwargs):
        assert stage[0].closed
        return unlink(file, **kwargs)

    monkeypatch.setattr(type(path), "unlink", check_closed)
    with pytest.raises(RuntimeError, match="failure"):
        _write_model_output(path, fail)
    assert not list(tmp_path.iterdir())
