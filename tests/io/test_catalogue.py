"""Only synthetic bytes are transferred in the catalogue tests."""

import sys
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest
from thegeodesy.data import DatasetManifest
from thegeodesy.data.records import load_record, save_record

from pygeoid.io import (
    _catalogue,
    collections,
    datasets,
    fetch_datasets,
    verify_datasets,
)


def test_offline_inventory(monkeypatch):
    monkeypatch.setitem(sys.modules, "pooch", None)
    assert {region.id for region in collections()} == {
        "colorado",
        "auvergne",
        "australia",
        "new-zealand",
        "japan",
        "lake-superior",
        "icgem",
    }
    assert datasets("japan") == ()
    assert len(datasets("colorado")) == 4
    assert [d.file.size for d in datasets()] == [
        3143821,
        20459598,
        132073480,
        36472,
        19764729,
        5620000,
    ]
    DatasetManifest([d.file for d in datasets()])
    for d in datasets():
        assert d.collection in {r.id for r in collections()}
        assert d.citation and d.provider and d.terms and d.digest_source and d.checked
        assert d.file.filename.split("/")[-1] == d.file.url.split("/")[-1]
    with pytest.raises(KeyError):
        datasets("unlisted")


def test_selected_editions_and_independent_offline_replay(tmp_path, monkeypatch):
    pytest.importorskip("pooch")
    entries = []
    responses = {}
    for i, d in enumerate(datasets()):
        data = f"synthetic {i}\r\n".encode()
        responses[d.file.url] = data
        f = replace(d.file, size=len(data), sha256=sha256(data).hexdigest())
        entries.append(replace(d, file=f))
    monkeypatch.setattr(_catalogue, "_DATASETS", tuple(entries))
    requests = []

    def download(url, output, pooch):
        requests.append(url)
        Path(output).write_bytes(responses[url])

    root = tmp_path / "cache"
    keys = [(d.file.id, d.file.edition) for d in entries]
    for bad in (
        [keys[0], (keys[1][0], "other")],
        [keys[0], keys[0]],
        [],
        [("unknown", "v1")],
    ):
        with pytest.raises((KeyError, ValueError)):
            fetch_datasets(bad, root=root, downloader=download)
    assert requests == [] and not root.exists()
    selected = [keys[1], keys[0], keys[-1]]
    retrieved = fetch_datasets(selected, root=root, downloader=download)
    assert [r.dataset for r in retrieved] == [entries[1], entries[0], entries[-1]]
    assert requests == [r.dataset.file.url for r in retrieved]
    assert not (root / entries[2].file.filename).exists()
    assert not (root / entries[3].file.filename).exists()
    save_record(root / "manifest", DatasetManifest([r.dataset.file for r in retrieved]))
    moved = root.rename(tmp_path / "moved")
    monkeypatch.setitem(sys.modules, "pooch", None)
    checked = verify_datasets(selected, root=moved)
    assert fetch_datasets(selected, root=moved, downloader=download) == checked
    assert len(requests) == 3
    monkeypatch.setattr(_catalogue, "_DATASETS", ())
    manifest = load_record(moved / "manifest")
    assert manifest.verify(moved) == {r.dataset.file.id: r.path for r in checked}
    supplied = tmp_path / "original"
    supplied.write_bytes(checked[0].path.read_bytes())
    assert checked[0].dataset.verify_local(supplied) == supplied
    supplied.write_bytes(b"damaged")
    with pytest.raises(ValueError):
        checked[0].dataset.verify_local(supplied)
    assert supplied.read_bytes() == b"damaged"


def test_failed_transport_never_publishes_partial_input(tmp_path):
    pytest.importorskip("pooch")

    def incomplete(url, output, pooch):
        Path(output).write_bytes(b"partial")
        raise ConnectionError("offline")

    d = datasets("auvergne")[0]
    with pytest.raises(OSError, match=d.file.id):
        fetch_datasets(
            [(d.file.id, d.file.edition)], root=tmp_path, downloader=incomplete
        )
    assert not (tmp_path / d.file.filename).exists()


def test_local_name_and_streaming_profile(tmp_path):
    from pygeoid.io.regional import inspect_records
    import os

    path=tmp_path/("survey.csv" if os.name=="nt" else "survey:2026.dat")
    payload=b"37 253 2221.10 979220.342 746 9999\n"
    path.write_bytes(payload)
    source=datasets()[0]
    file=replace(source.file,size=len(payload),sha256=sha256(payload).hexdigest())
    assert replace(source,file=file).verify_local(path)==path
    assert inspect_records("colorado.land",path)["unknown_years"]==1
    path.write_bytes(payload.replace(b"2221.10",b"nan"))
    with pytest.raises(ValueError):
        inspect_records("colorado.land",path)
