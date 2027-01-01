from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pytest

from pygeoid.io import _catalogue, datasets, fetch_datasets
from pygeoid.io._verified_coefficients import _verified_coefficients


def test_integrity(tmp_path, monkeypatch):
    buffer = BytesIO()
    with ZipFile(buffer, "w") as z:
        z.writestr("data.gfc", b"model")
    data = buffer.getvalue()
    d = datasets("icgem")[0]
    d = replace(
        d, file=replace(d.file, size=len(data), sha256=sha256(data).hexdigest())
    )
    monkeypatch.setattr(_catalogue, "_DATASETS", (d,))
    calls = []

    def transfer(url, output, pooch):
        calls.append(url)
        Path(output).write_bytes(data)

    keys = [(d.file.id, d.file.edition)]
    got = fetch_datasets(keys, root=tmp_path, downloader=transfer)[0]
    assert (
        fetch_datasets(keys, root=tmp_path, downloader=transfer)[0] == got
        and len(calls) == 1
    )
    kw = dict(member="data.gfc", source_limit=1000, content_limit=1000)
    with _verified_coefficients(d, got.path, **kw) as (s, source, content, member):
        assert s.read() == b"model" and member == "data.gfc"
        assert (
            source == sha256(data).hexdigest()
            and content == sha256(b"model").hexdigest()
        )
    got.path.write_bytes(b"x" * len(data))
    with pytest.raises(ValueError):
        with _verified_coefficients(d, got.path, **kw):
            pass

    def interrupted(url, output, pooch):
        Path(output).write_bytes(b"partial")
        raise ConnectionError("offline")

    other = tmp_path / "other"
    with pytest.raises(OSError):
        fetch_datasets(keys, root=other, downloader=interrupted)
    assert not (other / d.file.filename).exists()

    with pytest.raises(ValueError):
        fetch_datasets(keys, root=tmp_path, downloader=transfer)
    assert len(calls) == 1 and got.path.read_bytes() == b"x" * len(data)
    got.path.write_bytes(data)
    assert fetch_datasets(keys, root=tmp_path, downloader=interrupted)[0] == got
    assert got.path.read_bytes() == data
