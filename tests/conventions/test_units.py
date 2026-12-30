import math

import pytest
from astropy import units as astropy_units
from astropy.table import QTable
from numpy.testing import assert_allclose
from thegeodesy import u as shared

import pygeoid
from pygeoid.conventions import units


def test_shared_registry_and_astropy_scales():
    assert pygeoid.u is shared
    assert units.E.to(units.s**-2) == (1 * shared.Eotvos).m_as(shared.s**-2)
    assert units.rev.to(units.rad) == (1 * shared.rev).m_as(shared.rad)


def test_acceleration_aliases():
    assert units.m_per_s2 == astropy_units.m / astropy_units.s**2
    assert units.m2_per_s2 == astropy_units.m**2 / astropy_units.s**2


def test_eotvos_unit():
    assert units.E is units.Eotvos
    assert units.E.to(astropy_units.s**-2) == pytest.approx(1e-9)


def test_revolution_unit():
    assert units.rev is units.revolution
    assert units.rev.to(astropy_units.rad) == pytest.approx(math.tau)


def test_delegates_astropy_units():
    assert units.m is astropy_units.m
    assert units.mGal is astropy_units.mGal
    assert units.Quantity is astropy_units.Quantity


def test_saved_gravity_profile(tmp_path):
    # Synthetic ECSV input with the unit spellings used in PyGeoid 0.0.6.
    path = tmp_path / "profile.ecsv"
    path.write_text(
        """# %ECSV 1.0
# ---
# datatype:
# - {name: longitude, unit: rev, datatype: float64}
# - {name: gravity, unit: mGal, datatype: float64}
# - {name: gradient, unit: E, datatype: float64}
# schema: astropy-2.0
longitude gravity gradient
-0.25 981000 -3000
0.125 982000 -3200
""",
        encoding="ascii",
    )

    with astropy_units.add_enabled_units([units.rev, units.E]):
        profile = QTable.read(path, format="ascii.ecsv")

    assert profile["longitude"].unit is units.rev
    assert profile["gradient"].unit is units.E
    assert profile["gravity"].unit is units.mGal
    # Allow a few binary64 rounding steps for the unit conversions.
    assert_allclose(profile["longitude"].to_value(units.deg), [-90, 45], rtol=1e-15)
    assert_allclose(
        profile["gravity"].to_value(units.m_per_s2), [9.81, 9.82], rtol=1e-15
    )
    assert_allclose(
        profile["gradient"].to_value(units.s**-2), [-3e-6, -3.2e-6], rtol=1e-15
    )


def test_unknown_attribute_error():
    name = "not_a_real_unit"
    with pytest.raises(AttributeError, match=name):
        getattr(units, name)


def test_all_contains_pygeoid_units():
    assert set(units.__all__) == {
        "E",
        "Eotvos",
        "m_per_s2",
        "m2_per_s2",
        "rev",
        "revolution",
    }


def test_dir_contains_pygeoid_and_astropy_units():
    names = dir(units)

    assert "E" in names
    assert "Eotvos" in names
    assert "rev" in names
    assert "revolution" in names
    assert "m_per_s2" in names
    assert "m" in names
