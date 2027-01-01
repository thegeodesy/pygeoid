from hashlib import sha256
from zipfile import ZipFile

import pytest
from thegeodesy.data import DatasetFile

from pygeoid.io._catalogue import Dataset
from pygeoid.io._verified_coefficients import _verified_coefficients


def _dataset(data):
    f = DatasetFile(
        "synthetic",
        "v1",
        "x",
        len(data),
        sha256(data).hexdigest(),
        "https://example.invalid/x",
    )
    return Dataset(
        "test",
        f,
        "gravity",
        "description",
        "provider",
        "citation",
        "terms",
        "digest",
        "2026-12-31",
    )


@pytest.mark.parametrize("archive", [False, True])
def test_snapshot(tmp_path, archive, monkeypatch):
    p = tmp_path / "file"
    content = b"data"
    if archive:
        with ZipFile(p, "w") as z:
            z.writestr("dir/x", content)
    else:
        p.write_bytes(content)
    raw = p.read_bytes()
    d = _dataset(raw)
    kw = dict(
        member="dir/x" if archive else None, source_limit=1000, content_limit=1000
    )
    with _verified_coefficients(d, p, **kw) as (s, source, selected, m):
        assert (
            s.read() == content
            and source == sha256(raw).hexdigest()
            and selected == sha256(content).hexdigest()
        )
    assert s.closed
    p.write_bytes(b"x" * len(raw))
    with pytest.raises(ValueError):
        with _verified_coefficients(d, p, **kw):
            pass
    if not archive:
        p.write_bytes(raw)
        original = Dataset.verify_local

        def swap(self, path):
            path = original(self, path)
            path.write_bytes(b"swap")
            return path

        monkeypatch.setattr(Dataset, "verify_local", swap)
        with pytest.raises(ValueError, match="digest"):
            with _verified_coefficients(d, p, **kw):
                pass


@pytest.mark.parametrize("limit", [1.5, float("inf"), True, 0])
def test_source_limit(tmp_path, limit):
    path = tmp_path / "file"
    path.write_bytes(b"x")
    with pytest.raises(ValueError, match="budget"):
        with _verified_coefficients(
            _dataset(b"x"), path, source_limit=limit, content_limit=1
        ):
            pass
