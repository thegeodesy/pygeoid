"""Synthetic file editions exercise the offline Colorado readers."""

from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest
from thegeodesy.data import ObservationVector
from thegeodesy.metrology import Quantity

from pygeoid import u
from pygeoid.io import _catalogue, datasets, read_colorado_land, read_gravd_ms05
from pygeoid.io.regional import inspect_records

LAND = (
    " 39.125 253.875 1980.50 979010.125 0042 9999\n"
    " 39.125 253.875 1980.50 979010.126 0042 1984\n"
    " 38.875 254.125 2200.25 979020.500 9999 1971\n"
)


@pytest.fixture
def original(tmp_path, monkeypatch):
    def write(text, key="colorado.land"):
        path = tmp_path / "renamed.txt"
        payload = text.encode("ascii")
        path.write_bytes(payload)
        fixture = []
        for entry in datasets():
            if entry.file.id == key:
                file = replace(
                    entry.file, size=len(payload), sha256=sha256(payload).hexdigest()
                )
                entry = replace(entry, file=file)
            fixture.append(entry)
        monkeypatch.setattr(_catalogue, "_DATASETS", tuple(fixture))
        return path

    return write


def test_survey_identity_and_gravity_interpretation(original):
    path = original(LAND)
    data = read_colorado_land(path)
    r = data.readings

    assert data.survey_ids == ("0042", "0042", "9999")
    assert data.year_codes == ("9999", "1984", "1971")
    assert data.years == (None, 1984, 1971)
    assert r.gravity.ids == ("0042/1", "0042/2", "9999/3")
    assert inspect_records("colorado.land", path) == dict(
        records=3, groups=2, unknown_years=1, gravity_mGal=979010.125
    )
    assert not any(r.gravity.mask)
    np.testing.assert_array_equal(
        r.latitude.nominal.m_as(u.deg), [39.125, 39.125, 38.875]
    )
    np.testing.assert_array_equal(
        r.longitude.nominal.m_as(u.deg), [253.875, 253.875, 254.125]
    )
    assert r.height.reference.kind == "orthometric"
    assert r.height.reference.tide is None
    np.testing.assert_array_equal(
        r.height.values.nominal.m_as(u.m), [1980.5, 1980.5, 2200.25]
    )
    np.testing.assert_array_equal(
        r.gravity.values.nominal.m_as(u.mGal), [979010.125, 979010.126, 979020.5]
    )
    for q in (r.latitude, r.longitude, r.height.values, r.gravity.values):
        assert q.uncertainty.missing
    assert "free-air anomaly" in r.processing
    assert r.source.id == "colorado.land"
    assert r.source.edition == "ngs-2021"
    assert r.source.sha256 == sha256(path.read_bytes()).hexdigest()

    path.write_bytes(LAND.replace("0042", "0043").encode())
    with pytest.raises(ValueError, match="SHA-256"):
        read_colorado_land(path)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        read_colorado_land(path)


@pytest.mark.parametrize(
    "row",
    [
        "",
        "1 2 3 4 5",
        "1 2 3 4 5 1984 x",
        "1 2 3 4 a 1984",
        "1 2 3 4 5 84",
        "1 2 3 4 5 0000",
        "1 2 3 4 5 199?",
        "nan 2 3 4 5 1984",
        "91 2 3 4 5 1984",
        "1 360 3 4 5 1984",
        "1 -105 3 4 5 1984",
        "1 362 3 4 5 1984",
        "1 2 3 -4 5 1984",
    ],
)
def test_bad_land_record(original, row):
    path = original(LAND + row + "\n")

    with pytest.raises(ValueError):
        read_colorado_land(path)
    with pytest.raises(ValueError):
        inspect_records("colorado.land", path)


def test_unpaired_units_or_metadata(original):
    r = read_colorado_land(original(LAND)).readings
    with pytest.raises(ValueError, match="one latitude"):
        replace(r, latitude=r.latitude[0])
    with pytest.raises(ValueError):
        replace(r, longitude=Quantity([1, 2, 3] * u.dimensionless))
    with pytest.raises(ValueError):
        replace(r, gravity=ObservationVector(r.gravity.ids, r.height.values))
    with pytest.raises(ValueError, match="longitude convention"):
        replace(r, longitude=Quantity([-105, 255, 255] * u.deg))
    with pytest.raises(TypeError):
        replace(r, latitude=r.latitude.nominal)
    with pytest.raises(TypeError):
        replace(r, gravity=r.gravity.values)
    with pytest.raises(TypeError):
        replace(r, height=r.height.values)
    with pytest.raises(ValueError):
        replace(r, processing=" ")
    with pytest.raises(TypeError):
        replace(r, source="unverified")


def test_replacement_after_verification(original, monkeypatch):
    path = original(LAND)
    verify = _catalogue.Dataset.verify_local

    def swap(self, supplied):
        verified = verify(self, supplied)
        verified.write_bytes(LAND.replace("0042", "0043").encode())
        return verified

    monkeypatch.setattr(_catalogue.Dataset, "verify_local", swap)
    with pytest.raises(ValueError, match="changed after verification"):
        read_colorado_land(path)


def test_land_metadata_remains_paired(original):
    land = read_colorado_land(original(LAND))
    with pytest.raises(ValueError, match="per observation"):
        replace(land, survey_ids=("0042",))
    with pytest.raises(ValueError, match="survey ID"):
        replace(land, survey_ids=land.survey_ids[::-1])
    with pytest.raises(ValueError, match="year"):
        replace(land, year_codes=("9999", "3000", "1971"))
    with pytest.raises(TypeError):
        replace(land, year_codes=list(land.year_codes))


HEADER = "block,line,time(YYYYMMDDHHMMSS.SSS),lat(deg),lon(deg),h(m),g (mGal)  \n"
AIR = (
    HEADER
    + "MS05,005,20160901010203000,37.75,-108.25,6000.125,978050.0125\n"
    + "MS05,005,20160901010203001,37.75,-108.24,6000.124,978050.0124\n"
    + "MS05,105,20160901010203000,36.5,-107.25,5200.875,978120.80\n"
)


def test_ms05_identity_precision_and_processing(original):
    path = original(AIR, "colorado.ms05")
    data = read_gravd_ms05(path)
    r = data.readings

    # A floating-point conversion would merge the first two labels.
    assert float(data.time_labels[0]) == float(data.time_labels[1])
    assert inspect_records("colorado.ms05", path) == dict(
        records=3, groups=2, gravity_mGal=978050.0125
    )
    assert data.block == "MS05"
    assert data.line_ids == ("005", "005", "105")
    assert data.time_labels == (
        "20160901010203000",
        "20160901010203001",
        "20160901010203000",
    )
    assert r.gravity.ids == (
        "005/20160901010203000",
        "005/20160901010203001",
        "105/20160901010203000",
    )
    assert not any(r.gravity.mask)
    np.testing.assert_array_equal(r.latitude.nominal.m_as(u.deg), [37.75, 37.75, 36.5])
    np.testing.assert_array_equal(
        r.longitude.nominal.m_as(u.deg), [-108.25, -108.24, -107.25]
    )
    np.testing.assert_array_equal(
        r.height.values.nominal.m_as(u.m), [6000.125, 6000.124, 5200.875]
    )
    np.testing.assert_array_equal(
        r.gravity.values.nominal.m_as(u.mGal), [978050.0125, 978050.0124, 978120.80]
    )
    assert r.height.reference.kind == "ellipsoidal"
    assert "IGS08" in r.height.reference.datum
    assert r.height.reference.tide is None
    assert r.gravity.values.uncertainty.missing == ("colorado.ms05 gravity",)
    assert "median debiasing" in r.processing and "1 Hz" in r.processing
    assert r.source.id == "colorado.ms05"
    assert r.source.edition == "median-debiased-1hz"
    assert r.source.sha256 == sha256(path.read_bytes()).hexdigest()

    with pytest.raises(ValueError, match="per observation"):
        replace(data, time_labels=data.time_labels[:-1])
    with pytest.raises(ValueError, match="observation ID"):
        replace(data, line_ids=data.line_ids[::-1])
    with pytest.raises(TypeError):
        replace(data, time_labels=list(data.time_labels))
    with pytest.raises(ValueError, match="ellipsoidal"):
        replace(data, readings=read_colorado_land(original(LAND)).readings)


@pytest.mark.parametrize(
    "text",
    [
        HEADER,
        AIR.replace("g (mGal)", "g (Gal)"),
        AIR.replace("g (mGal)", "g (mGal),extra"),
        AIR.replace("MS05,", "MS03,", 1),
        AIR.replace("005,", "5.,", 1),
        AIR.replace("005,", ",", 1),
        AIR.replace("005,", "", 1),
        AIR.replace("20160901", "20160931"),
        AIR.replace("010203001", "010263001"),
        AIR.replace("010203001", "010203.001"),
        AIR.replace("010203001", "01020301"),
        AIR.replace("010203001", "0102030019"),
        AIR.replace("010203001", "010203000"),
        AIR.replace("010203001", "01020300X"),
        AIR.replace("6000.125", "inf"),
        AIR.replace("978050.0125", ""),
        AIR.replace("978050.0125", "0"),
        AIR.replace("37.75", "100.0"),
    ],
)
def test_malformed_ms05(original, text):
    path = original(text, "colorado.ms05")

    with pytest.raises(ValueError):
        read_gravd_ms05(path)
    with pytest.raises(ValueError):
        inspect_records("colorado.ms05", path)


@pytest.mark.parametrize("ending", ["\n", "\r\n", "\r"], ids=["lf", "crlf", "cr"])
@pytest.mark.parametrize(
    "profile, text, reader",
    [
        ("colorado.land", LAND, read_colorado_land),
        ("colorado.ms05", AIR, read_gravd_ms05),
    ],
)
def test_colorado_record_endings(original, ending, profile, text, reader):
    payload = text.replace("\n", ending)
    path = original(payload, profile)

    data = reader(path)
    controls = inspect_records(profile, path)

    readings = data.readings.gravity
    assert controls["records"] == len(readings.ids) == 3
    assert controls["groups"] == 2
    assert controls["gravity_mGal"] == readings.values.nominal.m_as(u.mGal)[0]
    assert path.read_bytes() == payload.encode("ascii")


def test_ms05_midnight_preserves_day_and_milliseconds(original):
    text = AIR.replace("20160901010203000", "20160901235959999").replace(
        "20160901010203001", "20160902000000000"
    )
    path = original(text, "colorado.ms05")

    data = read_gravd_ms05(path)
    controls = inspect_records("colorado.ms05", path)

    assert data.time_labels[:2] == ("20160901235959999", "20160902000000000")
    assert controls["records"] == 3


@pytest.mark.parametrize("label", ["20160901240000000", "20160901240000001"])
def test_ms05_reject_hour_24(original, label):
    path = original(AIR.replace("20160901010203000", label, 1), "colorado.ms05")

    with pytest.raises(ValueError, match=label):
        read_gravd_ms05(path)
    with pytest.raises(ValueError, match=label):
        inspect_records("colorado.ms05", path)


def test_wrong_edition_and_newlines(original):
    path = original(AIR, "colorado.ms05")
    with pytest.raises(ValueError, match="colorado.land"):
        read_colorado_land(path)
    altered = AIR.replace("\n", "\r\n").encode()
    path.write_bytes(altered)
    with pytest.raises(ValueError, match="colorado.ms05"):
        read_gravd_ms05(path)
    assert path.read_bytes() == altered


def test_nominal_sample_rate_preserves_gaps(original):
    text = AIR.replace("010203001", "010209001")
    path = original(text, "colorado.ms05")
    data = read_gravd_ms05(path)

    assert inspect_records("colorado.ms05", path)["records"] == 3
    assert len(data.readings.gravity.ids) == 3
    assert data.time_labels[1] == "20160901010209001"


def test_crossed_edition_or_vertical_reference(original):
    flight = read_gravd_ms05(original(AIR, "colorado.ms05"))
    land = read_colorado_land(original(LAND))
    r = flight.readings

    with pytest.raises(ValueError, match="MS05 edition"):
        replace(flight, readings=replace(r, source=land.readings.source))
    with pytest.raises(ValueError, match="land edition"):
        replace(land, readings=replace(land.readings, source=r.source))
    other = replace(r.height.reference, datum="other frame")
    with pytest.raises(ValueError, match="IGS08"):
        replace(flight, readings=replace(r, height=replace(r.height, reference=other)))


@pytest.mark.parametrize(
    "key, text, reader",
    [
        ("colorado.land", LAND, read_colorado_land),
        ("colorado.ms05", AIR, read_gravd_ms05),
    ],
)
@pytest.mark.parametrize("ambiguous", [False, True], ids=["retired", "conflict"])
def test_unsupported_path_reader_edition(
    original, monkeypatch, key, text, reader, ambiguous
):
    path = original(text, key)
    current = next(d for d in datasets() if d.file.id == key)
    revised = replace(current, file=replace(current.file, edition="revised"))
    active = (current, replace(current, role="other")) if ambiguous else (revised,)
    monkeypatch.setattr(_catalogue, "_DATASETS", active)

    # Even identical bytes cannot select another edition by ID alone.
    with pytest.raises(ValueError, match=f"Unsupported Colorado reader edition.*{key}"):
        reader(path)


@pytest.mark.parametrize(
    "key, text, reader",
    [
        ("colorado.land", LAND, read_colorado_land),
        ("colorado.ms05", AIR, read_gravd_ms05),
    ],
)
@pytest.mark.parametrize(
    "note",
    [
        " Original bytes retained.",
        " ",
        " Copied {source.filename} at 12:00 UTC.",
        " Archived at archive/original.dat.",
        " Archived at archive/mGal/original.dat.",
        " Source: archive/UTC/{source.filename}.",
        " Original mGal values retained.",
        " Original time labels retained.",
        " Copy verified. Source checked.",
        " SHA-256 verified.",
    ],
)
def test_processing_provenance(original, key, text, reader, note):
    data = reader(original(text, key))
    readings = data.readings
    processing = readings.processing + note.format(source=readings.source)
    annotated = replace(readings, processing=processing)

    assert replace(data, readings=annotated).readings is annotated


@pytest.mark.parametrize(
    "key, text, reader, field",
    [
        ("colorado.land", LAND, read_colorado_land, "survey IDs"),
        ("colorado.ms05", AIR, read_gravd_ms05, "line IDs"),
    ],
)
def test_identifier_provenance(original, key, text, reader, field):
    data = reader(original(text, key))
    readings = data.readings
    note = f" Original {field} retained."
    annotated = replace(readings, processing=readings.processing + note)

    assert replace(data, readings=annotated).readings is annotated


@pytest.mark.parametrize(
    "key, text, reader, expected, conflicting",
    [
        ("colorado.land", LAND, read_colorado_land, "orthometric", "ellipsoidal"),
        ("colorado.ms05", AIR, read_gravd_ms05, "ellipsoidal", "orthometric"),
    ],
)
def test_retained_heights_match_the_survey(
    original, key, text, reader, expected, conflicting
):
    data = reader(original(text, key))
    readings = data.readings

    def annotated(kind):
        note = f" Original {kind} heights retained."
        return replace(readings, processing=readings.processing + note)

    retained = annotated(expected)
    assert replace(data, readings=retained).readings is retained
    with pytest.raises(ValueError, match="gravity"):
        replace(data, readings=annotated(conflicting))


@pytest.mark.parametrize(
    "key, text, reader, convention, conflicts",
    [
        (
            "colorado.land",
            LAND,
            read_colorado_land,
            "Column 4 interpreted as observed gravity in mGal",
            ("Column 4 is a free-air anomaly.", "Heights are ellipsoidal."),
        ),
        (
            "colorado.ms05",
            AIR,
            read_gravd_ms05,
            "maximum median debiasing and resampling at 1 Hz",
            ("Resampled at 2 Hz.", "Time labels are UTC."),
        ),
    ],
)
def test_conflicting_processing(original, key, text, reader, convention, conflicts):
    data = reader(original(text, key))
    readings = data.readings
    concise = replace(readings, processing=f"Source checked. {convention}.")
    assert replace(data, readings=concise).readings is concise

    for description in (
        f"Not {convention}.",
        *conflicts,
        *(f"{readings.processing} {claim}" for claim in conflicts),
    ):
        with pytest.raises(ValueError, match="gravity"):
            replace(data, readings=replace(readings, processing=description))


@pytest.mark.parametrize(
    "key, text, reader",
    [
        ("colorado.land", LAND, read_colorado_land),
        ("colorado.ms05", AIR, read_gravd_ms05),
    ],
)
def test_lost_reader_conventions(original, key, text, reader):
    data = reader(original(text, key))
    with pytest.raises(ValueError, match="gravity"):
        replace(data, readings=replace(data.readings, processing="unspecified"))
    height = data.readings.height
    other = replace(height.reference, datum="unspecified")
    with pytest.raises(ValueError, match="orthometric|ellipsoidal"):
        replace(
            data,
            readings=replace(data.readings, height=replace(height, reference=other)),
        )
