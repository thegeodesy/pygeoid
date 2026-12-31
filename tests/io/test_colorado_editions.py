"""Exercise historical Colorado selections with synthetic original bytes."""

import socket
import sys
from dataclasses import replace
from hashlib import sha256
from importlib import reload
from pathlib import Path

import numpy as np
import pytest
from thegeodesy.data import DatasetManifest, TransferError
from thegeodesy.data.records import (
    load_record,
    restore_record,
    save_record,
    scientific_record,
)

from pygeoid import io, u
from pygeoid.io import (
    VerifiedDataset,
    _catalogue,
    _colorado,
    _editions,
    datasets,
    fetch_datasets,
    verify_datasets,
)
from pygeoid.io._colorado import _read_land_verified, _read_ms05_verified
from pygeoid.io._editions import resolve_saved

LAND = ("colorado.land", "ngs-2021")
MS05 = ("colorado.ms05", "median-debiased-1hz")
REFB = ("colorado.refb", "v050317a")
GPSBM = ("colorado.gpsbm", "v2.2")
GROUND = (
    b"39.125 254.25 1850.50 979010.125 0042 9999\r\n"
    b"38.875 255.50 2200.25 979020.500 9999 1971\r\n"
)
REVISED = GROUND.replace(b"979010", b"979011")
FLIGHT = (
    b"block,line,time(YYYYMMDDHHMMSS.SSS),lat(deg),lon(deg),h(m),g (mGal)\r\n"
    b"MS05,005,20160901010203000,38,-105,6000.125,978150.25\r\n"
    b"MS05,005,20160901010203001,38,-104,6100.500,978010.75\r\n"
)


def _unexpected(*args, **kwargs):
    pytest.fail("Unexpected discovery or network access during replay")


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", _unexpected)
    monkeypatch.setattr(socket.socket, "connect", _unexpected)
    monkeypatch.setattr(socket.socket, "connect_ex", _unexpected)


def _pin(entry, data, **changes):
    file = replace(
        entry.file, size=len(data), sha256=sha256(data).hexdigest(), **changes
    )
    return replace(entry, file=file)


def _write(root, entry, data):
    path = root / entry.file.filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


@pytest.fixture
def originals(tmp_path, monkeypatch):
    entries = {(d.file.id, d.file.edition): d for d in datasets()}
    land = _pin(entries[LAND], GROUND)
    flight = _pin(entries[MS05], FLIGHT)
    _write(tmp_path / "first", land, GROUND)
    _write(tmp_path / "first", flight, FLIGHT)

    # Approval and active discovery are independent even for the first snapshot.
    monkeypatch.setattr(_editions, "_APPROVED", _editions._index((land, flight)))
    monkeypatch.setattr(_catalogue, "_DATASETS", (land, flight))
    return land, flight


def _revision(land):
    return _pin(land, REVISED, edition="revised", filename="colorado/revised/land.dat")


@pytest.fixture
def snapshot(monkeypatch):
    """Restore the package index after testing a different catalogue at import."""
    with monkeypatch.context() as patch:
        yield patch
    reload(_editions)


def test_package_approval_survives_removal_from_discovery(snapshot):
    entries = {(d.file.id, d.file.edition): d for d in datasets()}
    snapshot.setattr(_catalogue, "_DATASETS", ())
    reload(_editions)
    assert tuple(_editions._APPROVED) == (LAND, MS05, REFB, GPSBM)
    for key in LAND, MS05, REFB, GPSBM:
        assert _editions._approved(key) is entries[key]
    with pytest.raises(TypeError):
        _editions._APPROVED[LAND] = entries[MS05]
    with pytest.raises(ValueError, match="Conflicting"):
        _editions._index((entries[LAND], replace(entries[LAND], terms="changed")))
    for name in ("resolve_saved", "_read_land_verified", "_read_ms05_verified"):
        assert not hasattr(io, name)


def _check_survey(survey, entry, height, gravity):
    assert survey.source == entry.file
    assert survey.height.reference.tide is None
    assert survey.height.values.nominal.units == u.m
    assert survey.gravity.values.nominal.units == u.mGal
    assert not any(survey.gravity.mask)
    # These source values are binary fractions. No conversion or rounding is due.
    np.testing.assert_array_equal(survey.height.values.nominal.m_as(u.m), height)
    np.testing.assert_array_equal(survey.gravity.values.nominal.m_as(u.mGal), gravity)
    for q in (
        survey.latitude,
        survey.longitude,
        survey.height.values,
        survey.gravity.values,
    ):
        assert q.uncertainty.missing


def test_reopen_relocated_surveys_after_default_change(
    tmp_path, originals, monkeypatch
):
    land, flight = originals
    first = tmp_path / "first"
    selected = verify_datasets([MS05, LAND], root=first)
    manifest = DatasetManifest(tuple(item.dataset.file for item in selected))
    save_record(first / "selection.json", manifest)
    root = first.rename(tmp_path / "moved")
    monkeypatch.chdir(tmp_path.parent)
    monkeypatch.setitem(sys.modules, "pooch", None)

    revised = _revision(land)
    _write(root, revised, REVISED)
    monkeypatch.setattr(_catalogue, "_DATASETS", (revised, flight))
    saved = load_record(root / "selection.json")
    assert saved.verify(root)[LAND[0]].read_bytes() == GROUND
    with pytest.raises(KeyError, match="colorado.land"):
        verify_datasets([MS05, LAND], root=root)
    current = verify_datasets([(LAND[0], "revised")], root=root)
    assert current[0].path.read_bytes() == REVISED

    # Neither resolution nor construction of the survey may ask for a default.
    monkeypatch.setattr(_catalogue, "datasets", _unexpected)
    monkeypatch.setattr(_colorado, "datasets", _unexpected)
    airborne, ground = resolve_saved(saved, root=root)
    assert airborne == VerifiedDataset(flight, root / flight.file.filename)
    assert ground == VerifiedDataset(land, root / land.file.filename)
    assert ground.dataset is land and airborne.dataset is flight

    terrestrial = _read_land_verified(ground)
    assert terrestrial.survey_ids == ("0042", "9999")
    assert terrestrial.year_codes == ("9999", "1971")
    assert terrestrial.years == (None, 1971)
    survey = terrestrial.readings
    assert survey.gravity.ids == ("0042/1", "9999/2")
    assert survey.height.reference.kind == "orthometric"
    assert survey.height.reference.datum == "Colorado land MSL (unspecified datum)"
    assert "observed gravity in mGal" in survey.processing
    _check_survey(survey, land, [1850.5, 2200.25], [979010.125, 979020.5])

    ms05 = _read_ms05_verified(airborne)
    assert ms05.block == "MS05"
    assert ms05.line_ids == ("005", "005")
    assert ms05.time_labels == ("20160901010203000", "20160901010203001")
    survey = ms05.readings
    assert survey.gravity.ids == ("005/20160901010203000", "005/20160901010203001")
    assert survey.height.reference.kind == "ellipsoidal"
    assert survey.height.reference.datum == "MS05 IGS08"
    assert "median debiasing and resampling at 1 Hz" in survey.processing
    _check_survey(survey, flight, [6000.125, 6100.5], [978150.25, 978010.75])
    assert not first.exists()
    assert ground.path.read_bytes() == GROUND
    assert airborne.path.read_bytes() == FLIGHT


def test_reopen_four_retained_editions_without_active_entries(tmp_path, snapshot):
    first = tmp_path / "first"
    payloads = (GROUND, FLIGHT, b"synthetic coefficients", b"synthetic marks")
    retained = tuple(
        _pin(entry, raw)
        for entry, raw in zip(datasets("colorado"), payloads, strict=True)
    )
    for entry, raw in zip(retained, payloads, strict=True):
        _write(first, entry, raw)
    land, flight, refb, gpsbm = retained
    snapshot.setattr(_catalogue, "_DATASETS", retained)
    keys = (GPSBM, LAND, REFB, MS05)
    selected = verify_datasets(keys, root=first)
    save_record(
        first / "selection", DatasetManifest(tuple(x.dataset.file for x in selected))
    )

    root = first.rename(tmp_path / "moved")
    assert not first.exists()
    snapshot.chdir(tmp_path.parent)
    snapshot.setitem(sys.modules, "pooch", None)
    snapshot.setattr(_catalogue, "_DATASETS", (_revision(land),))
    for key in keys:
        with pytest.raises(KeyError, match=key[0]):
            verify_datasets([key], root=root)

    # Initialise trust after retirement, with only the retained pins available.
    snapshot.setattr(_catalogue, "_RETAINED_COLORADO", retained)
    snapshot.setattr(_catalogue, "datasets", _unexpected)
    snapshot.setattr(_colorado, "datasets", _unexpected)
    reload(_editions)
    saved = load_record(root / "selection")
    items = _editions.resolve_saved(saved, root=root)
    assert items == tuple(
        VerifiedDataset(entry, root / entry.file.filename)
        for entry in (gpsbm, land, refb, flight)
    )
    assert _read_land_verified(items[1]).readings.source == land.file
    assert _read_ms05_verified(items[3]).readings.source == flight.file

    for item in items[0], items[2]:
        with pytest.raises(ValueError, match="approved edition"):
            _read_land_verified(item)
        with pytest.raises(ValueError, match="approved edition"):
            _read_ms05_verified(item)
        original = item.path.read_bytes()
        item.path.write_bytes(b"x" * len(original))
        with pytest.raises(ValueError, match="SHA-256"):
            _editions.resolve_saved(saved, root=root)
        item.path.write_bytes(original)


def test_distinct_editions_require_separate_manifests(tmp_path, originals, monkeypatch):
    land, _ = originals
    revised = _revision(land)
    root = tmp_path / "first"
    _write(root, revised, REVISED)
    with pytest.raises(ValueError, match="Duplicate dataset ID"):
        DatasetManifest((land.file, revised.file))

    old = DatasetManifest((land.file,))
    new = DatasetManifest((revised.file,))
    assert new.verify(root)[LAND[0]].read_bytes() == REVISED
    with pytest.raises(ValueError, match="Unsupported.*revised"):
        resolve_saved(new, root=root)

    # Even if both files are approved, only the old layout has a land reader.
    monkeypatch.setattr(_editions, "_APPROVED", _editions._index((land, revised)))
    (previous,) = resolve_saved(old, root=root)
    (latest,) = resolve_saved(new, root=root)
    assert previous.dataset == land and latest.dataset == revised
    assert previous.path != latest.path
    with pytest.raises(ValueError, match="approved edition"):
        _read_land_verified(latest)


@pytest.mark.parametrize(
    "change, raw",
    [
        ({"id": "other.land"}, GROUND),
        ({"edition": "unknown"}, GROUND),
        ({"filename": "renamed.dat"}, GROUND),
        ({"url": None}, GROUND),
        ({}, GROUND[:-1]),
        ({}, REVISED),
    ],
    ids=["id", "edition", "filename", "url", "truncated", "same-size"],
)
def test_a_saved_declaration_cannot_authorise_itself(
    tmp_path, originals, monkeypatch, change, raw
):
    land, _ = originals
    forged = _pin(land, raw, **change)
    root = tmp_path / "first"
    path = _write(root, forged, raw)
    saved = DatasetManifest((forged.file,))
    assert saved.verify(root) == {forged.file.id: path}
    monkeypatch.setattr(_catalogue, "_DATASETS", (forged,))
    key = forged.file.id, forged.file.edition
    assert verify_datasets([key], root=root) == (VerifiedDataset(forged, path),)

    with pytest.raises(ValueError, match="Unsupported|approved edition"):
        resolve_saved(saved, root=root)
    with pytest.raises(ValueError, match="approved edition"):
        _read_land_verified(VerifiedDataset(forged, path))
    assert path.read_bytes() == raw


@pytest.mark.parametrize(
    "index, raw, reader, reason",
    [
        (0, GROUND.replace(b"1971", b"2022"), _read_land_verified, "Invalid year"),
        (1, FLIGHT.replace(b"mGal", b"Gal"), _read_ms05_verified, "MS05 header"),
    ],
)
def test_replay_still_checks_record_layout(
    tmp_path, originals, monkeypatch, index, raw, reader, reason
):
    entry = _pin(originals[index], raw)
    monkeypatch.setattr(_editions, "_APPROVED", _editions._index((entry,)))
    _write(tmp_path, entry, raw)
    (item,) = resolve_saved(DatasetManifest((entry.file,)), root=tmp_path)
    with pytest.raises(ValueError, match=reason):
        reader(item)


def test_unknown_record_schema_and_non_manifest(tmp_path, originals):
    land, _ = originals
    record = scientific_record(DatasetManifest((land.file,)))
    record["version"] += 1
    with pytest.raises(ValueError, match="record version"):
        restore_record(record)
    with pytest.raises(TypeError, match="DatasetManifest"):
        resolve_saved(record, root=tmp_path)


@pytest.mark.parametrize(
    "field",
    [
        "collection",
        "role",
        "description",
        "provider",
        "citation",
        "terms",
        "digest_source",
        "checked",
    ],
)
def test_forged_metadata_with_intact_pin(tmp_path, originals, field):
    land, flight = originals
    for entry, reader in ((land, _read_land_verified), (flight, _read_ms05_verified)):
        forged = replace(entry, **{field: "conflicting"})
        path = tmp_path / "first" / entry.file.filename
        assert forged.verify_local(path) == path
        with pytest.raises(ValueError, match="approved edition and metadata"):
            reader(VerifiedDataset(forged, path))


def test_mismatched_readers_and_unverified_inputs(tmp_path, originals):
    land, flight = originals
    ground, airborne = resolve_saved(
        DatasetManifest((land.file, flight.file)), root=tmp_path / "first"
    )
    with pytest.raises(ValueError, match="colorado.ms05"):
        _read_ms05_verified(ground)
    with pytest.raises(ValueError, match="colorado.land"):
        _read_land_verified(airborne)
    with pytest.raises(TypeError, match="VerifiedDataset"):
        _read_land_verified(ground.path)


def test_missing_renamed_and_substituted_files(tmp_path, originals):
    land, _ = originals
    root = tmp_path / "first"
    saved = DatasetManifest((land.file,))
    (item,) = resolve_saved(saved, root=root)
    renamed = item.path.rename(tmp_path / "supplied.dat")
    with pytest.raises(FileNotFoundError, match="colorado.land"):
        resolve_saved(saved, root=root)
    with pytest.raises(FileNotFoundError):
        _read_land_verified(item)
    assert land.verify_local(renamed) == renamed
    assert io.read_colorado_land(renamed).readings.source == land.file

    renamed.write_bytes(REVISED)
    with pytest.raises(ValueError, match="SHA-256"):
        _read_land_verified(replace(item, path=renamed))
    renamed.rename(item.path)
    with pytest.raises(ValueError, match="SHA-256"):
        resolve_saved(saved, root=root)
    with pytest.raises(ValueError, match="SHA-256"):
        _read_land_verified(item)
    assert item.path.read_bytes() == REVISED


def test_managed_path_cannot_follow_link(tmp_path, originals):
    land, _ = originals
    root = tmp_path / "first"
    path = root / land.file.filename
    supplied = path.rename(tmp_path / "outside")
    path.symlink_to(supplied)

    with pytest.raises(ValueError, match="symbolic link"):
        resolve_saved(DatasetManifest((land.file,)), root=root)
    assert land.verify_local(supplied) == supplied


@pytest.mark.parametrize(
    "index, reader", [(0, _read_land_verified), (1, _read_ms05_verified)]
)
@pytest.mark.parametrize("component", ["file", "parent", "root"])
def test_redirect_after_resolution(tmp_path, originals, index, reader, component):
    entry = originals[index]
    root = tmp_path / "first"
    (item,) = resolve_saved(DatasetManifest((entry.file,)), root=root)
    target = {"file": item.path, "parent": item.path.parent, "root": root}[component]
    outside = target.rename(tmp_path / "outside")
    target.symlink_to(outside, target_is_directory=outside.is_dir())

    with pytest.raises(ValueError, match="symbolic link"):
        reader(item)

    # Identical bytes remain usable through explicit local verification.
    supplied = entry.verify_local(item.path)
    assert supplied.is_relative_to(outside)
    assert reader(VerifiedDataset(entry, supplied)).readings.source == entry.file


@pytest.mark.parametrize("when", ["before", "after"])
def test_redirect_during_reverification(tmp_path, originals, monkeypatch, when):
    land, _ = originals
    (item,) = resolve_saved(DatasetManifest((land.file,)), root=tmp_path / "first")
    verify = io.Dataset.verify_local

    def redirect(self, path):
        checked = verify(self, path) if when == "after" else None
        outside = path.parent.rename(tmp_path / "outside")
        path.parent.symlink_to(outside, target_is_directory=True)
        return checked if checked is not None else verify(self, path)

    monkeypatch.setattr(io.Dataset, "verify_local", redirect)
    with pytest.raises(ValueError, match="symbolic link"):
        _read_land_verified(item)


def test_replaced_after_ms05_verification(tmp_path, originals, monkeypatch):
    _, flight = originals
    (item,) = resolve_saved(DatasetManifest((flight.file,)), root=tmp_path / "first")
    verify = io.Dataset.verify_local

    def swap(self, path):
        checked = verify(self, path)
        checked.write_bytes(FLIGHT.replace(b"\r\n", b" \n"))
        return checked

    monkeypatch.setattr(io.Dataset, "verify_local", swap)
    with pytest.raises(ValueError, match="changed after verification"):
        _read_ms05_verified(item)


def test_failed_refresh_keeps_saved_original(tmp_path, originals, monkeypatch):
    land, flight = originals
    root = tmp_path / "first"
    saved = DatasetManifest((land.file,))
    revised = _revision(land)
    monkeypatch.setattr(_catalogue, "_DATASETS", (revised, flight))
    calls = []

    def interrupted(url, output, pooch):
        calls.append(url)
        Path(output).write_bytes(REVISED[:10])
        raise ConnectionError("Interrupted synthetic transfer")

    with pytest.raises(TransferError, match="colorado.land"):
        fetch_datasets([(LAND[0], "revised")], root=root, downloader=interrupted)
    assert not (root / revised.file.filename).exists()
    (item,) = resolve_saved(saved, root=root)
    assert item.path.read_bytes() == GROUND
    assert _read_land_verified(item).readings.source == land.file
    assert calls == [revised.file.url]


@pytest.mark.parametrize(
    "index, reader", [(0, _read_land_verified), (1, _read_ms05_verified)]
)
@pytest.mark.parametrize(
    "claim",
    [
        "Gravity is positive upwards.",
        "Timestamps are UTC.",
        "Time labels are UTC.",
        "Gravity values are in m/s².",
        "The fourth column is a terrain correction.",
        "The data are raw and unfiltered.",
        "Heights are relative to terrain.",
        "Source checked. Gravity is positive upwards.",
        "SHA-256 verified. Time labels are UTC.",
        "Archived at file.dat and gravity is positive upwards.",
    ],
)
def test_replay_rejects_reinterpretation(tmp_path, originals, index, reader, claim):
    manifest = DatasetManifest((originals[index].file,))
    (item,) = resolve_saved(manifest, root=tmp_path / "first")
    survey = reader(item)
    readings = survey.readings
    changed = replace(readings, processing=f"{readings.processing} {claim}")
    with pytest.raises(ValueError, match="gravity"):
        replace(survey, readings=changed)


@pytest.mark.parametrize(
    "index, reader", [(0, _read_land_verified), (1, _read_ms05_verified)]
)
@pytest.mark.parametrize(
    "note", ["Archived at archive/mGal/original.dat.", "SHA-256 verified."]
)
def test_replay_with_provenance_note(tmp_path, originals, index, reader, note):
    manifest = DatasetManifest((originals[index].file,))
    (item,) = resolve_saved(manifest, root=tmp_path / "first")
    survey = reader(item)
    readings = survey.readings
    processing = f"{readings.processing} {note}"
    annotated = replace(readings, processing=processing)
    assert replace(survey, readings=annotated).readings is annotated
