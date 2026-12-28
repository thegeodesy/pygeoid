"""Synthetic file editions exercise the offline Colorado readers."""

from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest
from thegeodesy.data import ObservationVector
from thegeodesy.metrology import Quantity

from pygeoid import u
from pygeoid.io import _catalogue, datasets, read_colorado_land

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
        "1 362 3 4 5 1984",
        "1 2 3 -4 5 1984",
    ],
)
def test_bad_land_record(original, row):
    with pytest.raises(ValueError):
        read_colorado_land(original(LAND + row + "\n"))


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
