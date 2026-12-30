import pickle
from decimal import Decimal

import astropy.units as u
import numpy as np
import pytest
from astropy.uncertainty import Distribution
from astropy.utils.masked import Masked
from thegeodesy import u as shared
from thegeodesy.metrology import Quantity

import pygeoid.conventions.constants.iers2010 as iers2010


def test_earth_gm_common_estimate():
    tcg = iers2010.GM_earth_tcg
    tt = iers2010.GM_earth_tt
    assert tcg.unit == tt.unit == u.m**3 / u.s**2
    assert tcg.value == 398_600_441_800_000
    assert tcg.uncertainty == 800_000
    assert tcg.reference == tt.reference
    assert tcg.si is tcg
    assert tt.si is tt
    assert "Ries et al." in tcg.reference

    # IERS 2010, section 1.2. Use the decimal definition of the rate
    # independently of the implementation, allowing one binary64 rounding.
    rate = 1 - Decimal("6.969290134e-10")
    expected = float(Decimal(800_000) * rate)
    assert type(tt.uncertainty) is float  # Preserve plain scalar serialisation.
    np.testing.assert_array_max_ulp(tt.uncertainty, expected, maxulp=1)

    scaled = iers2010.tcg_to_tt(tcg).to_value(u.m**3 / u.s**2)
    expected = float(Decimal(398_600_441_800_000) * rate)
    np.testing.assert_array_max_ulp(scaled, expected, maxulp=1)
    # The published TT value is rounded to the nearest 10^5 m³/s².
    assert tt.value == 398_600_441_500_000
    assert abs(tt.value - scaled) < 50_000


def test_tcg_to_tt_preserves_astropy_units_and_shape():
    # The legacy interface accepts arbitrary shapes and bare numbers.
    values = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    unit = u.km**3 / u.s**2
    scaled = iers2010.tcg_to_tt(values * unit)
    assert scaled.unit == unit
    assert scaled.shape == (2, 3)
    expected = values * float(1 - Decimal("6.969290134e-10"))
    np.testing.assert_array_equal(scaled.value, expected)
    assert iers2010.tcg_to_tt(1).unit == u.dimensionless_unscaled
    assert iers2010.tcg_to_tt(2 * u.m) == expected[0, 1] * u.m


def test_tcg_to_tt_shared_gravitational_parameters():
    unit = shared.m**3 / shared.s**2
    gm = Quantity(398_600_441_800_000 * unit, uncertainty=800_000)
    scaled = iers2010.tcg_to_tt(gm)

    assert isinstance(scaled, Quantity)
    assert scaled.responses.keys() == gm.responses.keys()
    assert scaled.uncertainty.std.magnitude == iers2010.GM_earth_tt.uncertainty
    assert iers2010.tcg_to_tt(gm.nominal) == scaled.nominal


def test_tcg_to_tt_retains_kilometres_before_scaling():
    # Converting to SI in single precision first would round away more
    # than the TT correction. These binary32 inputs are exactly representable.
    values = np.array([398600.4375, 401234.28125], dtype=np.float32)
    unit = u.km**3 / u.s**2
    gm = values * unit
    scaled = iers2010.tcg_to_tt(gm)

    rate = 1 - Decimal("6.969290134e-10")
    expected = [float(Decimal(float(value)) * rate) for value in values]
    assert scaled.unit == unit and scaled.dtype == np.float64
    np.testing.assert_array_max_ulp(scaled.value, expected, maxulp=1)
    np.testing.assert_array_equal(gm.value, values)


def test_tcg_to_tt_keeps_legacy_masks():
    gm = Masked([1.0, 2.0] * u.m**3 / u.s**2, mask=[False, True])
    scaled = iers2010.tcg_to_tt(gm)
    np.testing.assert_array_equal(scaled.mask, gm.mask)
    assert scaled.unit == gm.unit
    assert scaled[0] == float(1 - Decimal("6.969290134e-10")) * gm.unit


def test_tcg_to_tt_scales_every_astropy_sample():
    unit = u.m**3 / u.s**2
    samples = np.arange(1.0, 11.0).reshape(2, 5) * unit
    factor = float(1 - Decimal("6.969290134e-10"))
    for values in (samples[0], samples):
        result = iers2010.tcg_to_tt(Distribution(values))
        assert result.distribution.unit == unit
        np.testing.assert_array_equal(result.distribution.value, values.value * factor)


def test_tcg_to_tt_preserves_other_pint_inputs():
    array = np.arange(1.0, 5.0).reshape(2, 2) * shared.m**3 / shared.s**2
    factor = float(1 - Decimal("6.969290134e-10"))
    for value in (12 * shared.m, array):
        result = iers2010.tcg_to_tt(value)
        assert result.units == value.units
        assert result.magnitude.unit == u.dimensionless_unscaled
        np.testing.assert_array_equal(result.magnitude.value, value.magnitude * factor)


def test_tcg_to_tt_uses_shared_result_in_the_input_unit(monkeypatch):
    def scale(value):
        assert value.units == shared.km**3 / shared.s**2
        assert value.magnitude == 12
        return 7 * value.units

    monkeypatch.setattr(iers2010, "_tcg_to_tt_gm", scale)
    unit = u.km**3 / u.s**2
    assert iers2010.tcg_to_tt(12 * unit) == 7 * unit


def test_equatorial_gravity():
    assert iers2010.ge.unit == u.m / u.s**2
    assert iers2010.ge.value == 9.7803278
    assert iers2010.ge.uncertainty == 1e-6
    assert "zero tide" in iers2010.ge.name


def test_updated_geoid_potential():
    geoid = iers2010.W0
    assert geoid.unit == u.m**2 / u.s**2
    assert geoid.value == 62_636_853.4
    assert geoid.uncertainty == 0.02
    assert "v1.3.0" in geoid.reference
    assert "IAG 2015 Resolution No. 1" in geoid.reference
    assert "zero tide" not in geoid.name
    assert iers2010.W0_IHRF is geoid
    # The 2017 update to W0 left the tabulated scale factor unchanged.
    assert iers2010.R0.to_value(u.m) == 6_363_672.6


@pytest.mark.parametrize(
    ("constant", "old_name"),
    [
        (
            iers2010.W0,
            "Potential of the geoid (TCG-compatible, zero tide; same as the IHRF "
            "conventional W0 value from IAG 2015 Resolution No. 1)",
        ),
        (iers2010.R0, "Geopotential scale factor GM_earth / W0 (TCG-compatible)"),
    ],
)
def test_saved_constant_si_lookup(monkeypatch, constant, old_name):
    # Reproduce the display names stored by 0.0.6 in a separate registry.
    with monkeypatch.context() as previous:
        previous.setattr(iers2010.IERS2010, "_registry", {})
        saved = iers2010.IERS2010(
            constant.abbrev,
            old_name,
            constant.value,
            constant.unit,
            constant.uncertainty,
            system="si",
        )
        data = pickle.dumps(saved)

    restored = pickle.loads(data)
    assert restored.name == old_name
    assert restored.si is constant
    assert constant.name != old_name


def test_l2_shida_number():
    np.testing.assert_almost_equal(
        iers2010.l2_shida_number().value, iers2010.l2.value, 4
    )

    np.testing.assert_almost_equal(
        iers2010.l2_shida_number(lat=0 * u.deg).value, iers2010.l2.value - 0.0002 / 2, 4
    )

    np.testing.assert_almost_equal(
        iers2010.l2_shida_number(lat=90 * u.deg).value, iers2010.l2.value + 0.0002, 4
    )


def test_h2_love_number():
    np.testing.assert_almost_equal(
        iers2010.h2_love_number().value, iers2010.h2.value, 4
    )

    np.testing.assert_almost_equal(
        iers2010.h2_love_number(lat=0 * u.deg).value, iers2010.h2.value + 0.0006 / 2, 4
    )

    np.testing.assert_almost_equal(
        iers2010.h2_love_number(lat=90 * u.deg).value, iers2010.h2.value - 0.0006, 4
    )


def test_degree_two_latitude_arrays():
    assert iers2010.h2_love_number() is iers2010.h2
    assert iers2010.l2_shida_number() is iers2010.l2
    latitude = np.array([[-np.pi / 2, 0, np.pi / 2]]) * u.rad
    # P2 is 1 at both poles and -1/2 at the equator. Allow binary64 rounding.
    for function, expected in [
        (iers2010.h2_love_number, [[0.6072, 0.6081, 0.6072]]),
        (iers2010.l2_shida_number, [[0.0849, 0.0846, 0.0849]]),
    ]:
        result = function(latitude)
        assert result.unit == u.one
        np.testing.assert_allclose(result.value, expected, rtol=1e-15)


@pytest.mark.parametrize("number", [iers2010.h2_love_number, iers2010.l2_shida_number])
def test_latitude_conventions_and_missing_values(number):
    angles = Masked([30.0, 0.0, np.nan] * u.deg, mask=[False, True, False])
    result = number(angles)

    np.testing.assert_array_equal(result.mask, [False, True, False])
    assert np.isnan(result[2])
    # 30° and 150° have the same sine. Allow rounding of the angular conversion.
    for value in (np.pi / 6, 150 * u.deg):
        np.testing.assert_allclose(number(value).value, result[0].value, rtol=1e-15)
