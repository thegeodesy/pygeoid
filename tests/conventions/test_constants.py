import pytest
from astropy import constants as astropy_constants
from astropy import units as u

from pygeoid.conventions import constants
from pygeoid.conventions.constants import de440, iers2010


def test_constant_aliases():
    assert iers2010.W0_IHRF is iers2010.W0
    love = iers2010.DEGREE2_LOVE_NUMBERS
    assert love["k"] is iers2010.k2
    assert love["l"] is iers2010.l2_shida_number() is iers2010.l2
    assert love["h"] is iers2010.h2_love_number() is iers2010.h2


def test_de440_catalogue():
    bodies = (
        "sun mercury venus earth mars_system jupiter_system saturn_system "
        "uranus_system neptune_system pluto_system moon ceres vesta"
    )
    names = {f"GM_{body}" for body in bodies.split()}

    assert names <= set(de440.__all__)
    assert issubclass(de440.DE440, astropy_constants.Constant)
    for name in names:
        parameter = getattr(de440, name)
        assert type(parameter) is de440.DE440
        assert parameter.abbrev == name
        assert parameter.unit == u.km**3 / u.s**2
        assert parameter.reference


def test_iers2010_catalogue():
    names = (
        "c k L_G L_B TDB0 theta0 dtheta_dt G GM_sun J2_sun mu GM_earth_tcg "
        "GM_earth_tt a J2_earth rf ge W0 W0_IHRF R0 H eps0 au L_C k2 h2 l2 k20"
    )

    assert issubclass(iers2010.IERS2010, astropy_constants.Constant)
    for name in names.split():
        assert type(getattr(iers2010, name)) is iers2010.IERS2010


def test_delegates_astropy_constants():
    assert constants.G is astropy_constants.G
    assert constants.g0 is astropy_constants.g0
    assert constants.c is astropy_constants.c
    assert constants.Constant is astropy_constants.Constant


def test_unknown_attribute_error():
    name = "not_a_real_constant"
    with pytest.raises(AttributeError, match=name):
        getattr(constants, name)


def test_all_is_empty():
    assert constants.__all__ == []


def test_dir_contains_astropy_constants():
    names = dir(constants)

    assert "G" in names
    assert "g0" in names
    assert "c" in names
