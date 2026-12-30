import math
from dataclasses import replace

import pytest
from astropy import constants as astropy_constants
from astropy import units as u
from thegeodesy import u as shared
from thegeodesy.conventions import de440 as shared_de440
from thegeodesy.conventions import iers2010 as shared_iers

from pygeoid.conventions import constants, units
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


@pytest.mark.parametrize(
    ("catalogue", "legacy"), [(shared_de440, de440), (shared_iers, iers2010)]
)
def test_published_values_and_uncertainties(catalogue, legacy):
    for symbol in catalogue.__all__:
        if symbol in {"info", "DEGREE2_LOVE_NUMBERS"}:
            continue
        value = getattr(legacy, symbol)
        record = catalogue.info(symbol)
        assert value.system == "si"
        assert value.value == record.value
        if symbol == "W0_IHRF":
            # The original Astropy alias describes the geoid estimate.
            assert record.standard_uncertainty == 0
            assert value.uncertainty == 0.02
        elif record.standard_uncertainty is None:
            if legacy is de440:
                assert value.uncertainty == ""
            else:
                assert symbol == "J2_sun" and math.isnan(value.uncertainty)
        else:
            assert value.uncertainty == record.standard_uncertainty


def test_legacy_labels_and_units():
    assert iers2010.theta0.unit is units.rev
    assert iers2010.dtheta_dt.unit == units.rev / u.day
    assert iers2010.eps0.unit == u.arcsec
    assert iers2010.k.unit == u.dimensionless_unscaled
    assert iers2010.G.unit == u.m**3 / (u.kg * u.s**2)
    assert iers2010.GM_earth_tcg.abbrev == iers2010.GM_earth_tt.abbrev == "GM_earth"
    assert iers2010.GM_earth_tcg.name.endswith("(TCG-compatible)")
    assert iers2010.GM_earth_tt.name.endswith("(TT-compatible)")
    assert de440.GM_mars_system.name.startswith("Mars system ")
    assert "Konopliv" in de440.GM_mercury.reference


def test_adapters_follow_the_released_records(monkeypatch):
    # Changing the record should change its magnitude, unit and uncertainty
    # together, even if a separate nominal lookup would give the old value.
    original = shared_de440.info("GM_earth")
    example = replace(
        original, value=12.0, unit=shared.m**3 / shared.s**2, standard_uncertainty=0.5
    )
    monkeypatch.setattr(shared_de440, "info", lambda symbol: example)
    monkeypatch.setattr(de440.DE440, "_registry", {})
    result = de440._parameter("GM_example", "Example")
    assert result.value == 12
    assert result.unit == u.m**3 / u.s**2
    assert result.uncertainty == 0.5

    monkeypatch.setattr(shared_iers, "info", lambda symbol: example)
    monkeypatch.setattr(iers2010.IERS2010, "_registry", {})
    result = iers2010._standard("example", "Example")
    assert result.value == 12
    assert result.unit == u.m**3 / u.s**2
    assert result.uncertainty == 0.5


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
