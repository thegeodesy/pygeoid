"""Check original byte identities offline. Scientific replay needs separate controls."""

import socket
import sys
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest
from thegeodesy.data import DatasetManifest, TransferError
from thegeodesy.data.records import load_record, save_record

from pygeoid.io import (
    VerifiedDataset,
    _catalogue,
    datasets,
    fetch_datasets,
    verify_datasets,
)

FLIGHT = ("colorado.ms05", "median-debiased-1hz")
LAND = ("colorado.land", "ngs-2021")
GRAVITY = ("auvergne.gravity", "v3")
REFB = ("colorado.refb", "v050317a")
GPSBM = ("colorado.gpsbm", "v2.2")

# Synthetic originals in request order, independent of the catalogue order.
ORIGINALS = {
    FLIGHT: b"MS05 flight\n",
    LAND: b"land survey\n",
    GRAVITY: b"1 45 2 100 101 102 9.81 3\r\n2 46 1 200 201 202 9.80 5\r\n",
    REFB: b"2 0 -1.0D-06 0\n",
    GPSBM: b"benchmark A\n",
}
REVISED_GRAVITY = ORIGINALS[GRAVITY].replace(b"9.81", b"9.82")


@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Unexpected network access during regional acquisition")

    monkeypatch.setattr(socket, "getaddrinfo", unexpected)
    monkeypatch.setattr(socket.socket, "connect", unexpected)
    monkeypatch.setattr(socket.socket, "connect_ex", unexpected)


@pytest.fixture
def catalogue(monkeypatch):
    entries = {}
    for entry in datasets():
        key = entry.file.id, entry.file.edition
        if key in ORIGINALS:
            data = ORIGINALS[key]
            file = replace(entry.file, size=len(data), sha256=sha256(data).hexdigest())
            entry = replace(entry, file=file)
        entries[key] = entry

    # Keep unselected entries, including ICGEM, available for lookup.
    monkeypatch.setattr(_catalogue, "_DATASETS", tuple(entries.values()))
    return entries


class _Downloader:
    def __init__(self, catalogue):
        self.keys = {entry.file.url: key for key, entry in catalogue.items()}
        self.responses = ORIGINALS.copy()
        self.calls = []

    def __call__(self, url, output, pooch):
        key = self.keys[url]
        self.calls.append(key)
        data = self.responses[key]
        if data is None:
            Path(output).write_bytes(b"partial")
            raise ConnectionError("Interrupted transfer")
        Path(output).write_bytes(data)


@pytest.fixture
def download(catalogue):
    pytest.importorskip("pooch")
    return _Downloader(catalogue)


def _check_cache(root, catalogue, selection, verified):
    expected = tuple(
        VerifiedDataset(catalogue[key], root / catalogue[key].file.filename)
        for key in selection
    )
    assert verified == expected
    assert {p: p.read_bytes() for p in root.rglob("*") if p.is_file()} == {
        item.path: ORIGINALS[key] for item, key in zip(expected, selection, strict=True)
    }


@contextmanager
def _input_error(error, key):
    with pytest.raises(error) as caught:
        yield caught
    assert caught.type is error
    assert key[0] in str(caught.value)


@pytest.mark.parametrize("key", ORIGINALS, ids=lambda key: key[0])
def test_fetch_only_one_regional_input(tmp_path, catalogue, download, key):
    fetched = fetch_datasets([key], root=tmp_path, downloader=download)

    assert download.calls == [key]
    _check_cache(tmp_path, catalogue, [key], fetched)
    assert verify_datasets([key], root=tmp_path) == fetched


def _revise_gravity_edition(monkeypatch, previous):
    revised = replace(
        previous.file,
        edition="revised",
        filename="auvergne/revised/gravity.dat",
        sha256=sha256(REVISED_GRAVITY).hexdigest(),
    )
    active = tuple(
        replace(entry, file=revised) if entry == previous else entry
        for entry in datasets()
    )
    monkeypatch.setattr(_catalogue, "_DATASETS", active)
    return revised


def test_selective_fetch_and_relocation(tmp_path, monkeypatch, catalogue, download):
    job = tmp_path / "job"
    root = job / "cache"
    selection = []
    fetched = ()
    for batch in ((FLIGHT, LAND), (GRAVITY,), (REFB,), (GPSBM,)):
        fetched += fetch_datasets(batch, root=root, downloader=download)
        selection.extend(batch)
        assert download.calls == selection
        _check_cache(root, catalogue, selection, fetched)

    manifest = DatasetManifest(tuple(item.dataset.file for item in fetched))
    save_record(job / "inputs.json", manifest)
    moved = job.rename(tmp_path / "moved")
    assert not job.exists()
    monkeypatch.setitem(sys.modules, "pooch", None)

    root = moved / "cache"
    checked = verify_datasets(selection, root=root)
    assert fetch_datasets(selection, root=root, downloader=download) == checked
    _check_cache(root, catalogue, selection, checked)

    revised = _revise_gravity_edition(monkeypatch, catalogue[GRAVITY])
    with _input_error(KeyError, GRAVITY):
        verify_datasets(selection, root=root)
    with _input_error(KeyError, GRAVITY):
        fetch_datasets(selection, root=root, downloader=download)
    with _input_error(FileNotFoundError, GRAVITY):
        verify_datasets([(revised.id, revised.edition)], root=root)

    saved = load_record(moved / "inputs.json")
    assert saved.entries == tuple(catalogue[key].file for key in selection)
    paths = saved.verify(root)
    assert list(paths.items()) == [
        (key[0], root / catalogue[key].file.filename) for key in selection
    ]
    assert len(set(paths.values())) == 5
    assert len({path.read_bytes() for path in paths.values()}) == 5

    for index, key in enumerate(selection):
        renamed = paths[key[0]].rename(tmp_path / f"original-{index}.dat")
        assert catalogue[key].verify_local(renamed) == renamed
        assert renamed.read_bytes() == ORIGINALS[key]

    with _input_error(FileNotFoundError, FLIGHT):
        saved.verify(root)
    assert download.calls == selection
    assert not job.exists()


def test_missing_fetch_extra(tmp_path, monkeypatch, catalogue):
    monkeypatch.setitem(sys.modules, "pooch", None)
    download = _Downloader(catalogue)

    with pytest.raises(ImportError, match=r"thegeodesy\[fetch\]") as caught:
        fetch_datasets([GRAVITY], root=tmp_path, downloader=download)

    assert caught.type is ImportError
    assert download.calls == []
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "response",
    [
        pytest.param(b"<html>error</html>".ljust(len(ORIGINALS[GRAVITY])), id="html"),
        pytest.param(ORIGINALS[GRAVITY].replace(b"\r\n", b" \n", 1), id="broken-crlf"),
        pytest.param(None, id="interrupted"),
    ],
)
def test_later_transfer_failure_and_retry(tmp_path, catalogue, download, response):
    download.responses[GRAVITY] = response
    selection = [FLIGHT, GRAVITY]

    with _input_error(TransferError, GRAVITY) as caught:
        fetch_datasets([*selection, LAND], root=tmp_path, downloader=download)

    cause = ConnectionError if response is None else ValueError
    assert type(caught.value.__cause__) is cause
    assert download.calls == selection
    assert not (tmp_path / catalogue[GRAVITY].file.filename).exists()
    with _input_error(FileNotFoundError, GRAVITY):
        verify_datasets(selection, root=tmp_path)
    first = verify_datasets([FLIGHT], root=tmp_path)
    _check_cache(tmp_path, catalogue, [FLIGHT], first)

    download.responses[GRAVITY] = ORIGINALS[GRAVITY]
    retried = fetch_datasets(selection, root=tmp_path, downloader=download)
    assert download.calls == [FLIGHT, GRAVITY, GRAVITY]
    _check_cache(tmp_path, catalogue, selection, retried)


@pytest.mark.parametrize(
    "damaged",
    [
        pytest.param(REVISED_GRAVITY, id="different-digest"),
        pytest.param(ORIGINALS[GRAVITY].replace(b"\r\n", b"\n", 1), id="missing-cr"),
    ],
)
def test_local_corruption_is_never_repaired(
    tmp_path, monkeypatch, catalogue, download, damaged
):
    root = tmp_path / "cache"
    selection = [LAND, GRAVITY]
    land, gravity = fetch_datasets(selection, root=root, downloader=download)
    manifest = DatasetManifest((land.dataset.file, gravity.dataset.file))
    save_record(tmp_path / "manifest.json", manifest)
    gravity.path.write_bytes(damaged)

    with _input_error(ValueError, GRAVITY):
        verify_datasets(selection, root=root)
    with _input_error(ValueError, GRAVITY):
        fetch_datasets(selection, root=root, downloader=download)

    # Even the exact bytes of a later edition must fail the saved check.
    _revise_gravity_edition(monkeypatch, catalogue[GRAVITY])
    saved = load_record(tmp_path / "manifest.json")
    with _input_error(ValueError, GRAVITY):
        saved.verify(root)
    assert gravity.path.read_bytes() == damaged
    assert land.path.read_bytes() == ORIGINALS[LAND]
    assert download.calls == selection

    supplied = gravity.path.rename(tmp_path / "renamed.dat")
    with _input_error(ValueError, GRAVITY):
        catalogue[GRAVITY].verify_local(supplied)
    assert supplied.read_bytes() == damaged
