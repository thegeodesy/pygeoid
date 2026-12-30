"""Check the source units and signs of offline regional data without Astropy."""

import pytest

from pygeoid.io.regional import inspect_records

# Small synthetic records in the source layouts. No field observations.
LAND = (
    b"39.125 253.875 1980.50 979010.125 0042 9999\n"
    b"38.875 254.125 2200.25 979020.500 42 1984\n"
)
MS05 = (
    b"block,line,time(YYYYMMDDHHMMSS.SSS),lat(deg),lon(deg),h(m),g (mGal)\n"
    b"MS05,005,20160901010203000,38,-105,6000,978150.125\n"
    b"MS05,005,20160901010204000,38,-104,6100,978000\n"
    b"MS05,015,20160902010204000,38,-104,6000,978220\n"
)
GPSBM = (
    b"index,latitude,longitude,igs08_geodetic_ht,navd88_orthometric_ht,pid,state,x\n"
    b"1,38,-105,1900.250,1919.375,A,CO,0\n"
    b"2,38,-104,1500.000,1508.000,B,CO,0\n"
)
AUVERGNE = (
    b"1 45.5 2.25 200 201 202 9.802125 -15.5\r\n"
    b"2 45.0 -0.50 100 101 102 9.800125 20.5\r\n"
)


@pytest.mark.parametrize(
    "profile, original, expected",
    [
        (
            "colorado.land",
            LAND,
            dict(records=2, groups=2, unknown_years=1, gravity_mGal=979010.125),
        ),
        ("colorado.ms05", MS05, dict(records=3, groups=2, gravity_mGal=978150.125)),
        # The benchmark reports ellipsoidal minus orthometric height.
        (
            "colorado.gpsbm",
            GPSBM,
            dict(records=2, groups=2, height_difference_m=-19.125),
        ),
        # Gravity is the first reading in SI, longitude the westernmost of both.
        (
            "auvergne.gravity",
            AUVERGNE,
            dict(records=2, gravity_m_s2=9.802125, west_deg=-0.5),
        ),
    ],
)
def test_inspect_original_units(tmp_path, profile, original, expected):
    path = tmp_path / "regional.dat"
    path.write_bytes(original)

    controls = inspect_records(profile, path)

    assert controls == expected
    assert path.read_bytes() == original


@pytest.mark.parametrize(
    "profile, invalid, reason",
    [
        ("colorado.land", LAND.replace(b"0042", b"+042"), "survey ID.*row 1"),
        ("colorado.land", LAND.replace(b"1984", b"2022"), "year.*row 2"),
        ("colorado.land", LAND.replace(b"9999", b"09999"), "year.*row 1"),
        ("colorado.ms05", MS05.replace(b"mGal", b"Gal"), "header"),
        ("colorado.ms05", MS05.replace(b"03000,", b"0300,"), "timestamp"),
        (
            "colorado.ms05",
            MS05.replace(b"20160901", b"20160931", 1),
            "timestamp.*20160931010203000",
        ),
        ("colorado.gpsbm", GPSBM.replace(b",A,CO,", b",,CO,"), "benchmark"),
        ("auvergne.gravity", AUVERGNE.replace(b"\r\n", b"\n"), "ending"),
        ("auvergne.gravity", AUVERGNE.replace(b"45.0", b"91.0"), "coordinates"),
        ("auvergne.gravity", b"", "Empty"),
    ],
)
def test_reject_incompatible_regional_records(tmp_path, profile, invalid, reason):
    path = tmp_path / "invalid.dat"
    path.write_bytes(invalid)

    with pytest.raises(ValueError, match=reason):
        inspect_records(profile, path)
    assert path.read_bytes() == invalid


@pytest.mark.parametrize("separated", [False, True])
def test_ms05_duplicate_line_and_time(tmp_path, separated):
    header, first, _, other_line = MS05.splitlines(keepends=True)
    original = header + first + (other_line if separated else b"") + first
    path = tmp_path / "flight.csv"
    path.write_bytes(original)

    with pytest.raises(ValueError, match="Duplicate.*005/20160901010203000"):
        inspect_records("colorado.ms05", path)
    assert path.read_bytes() == original
