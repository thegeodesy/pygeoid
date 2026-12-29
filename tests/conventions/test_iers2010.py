from decimal import Decimal

import astropy.units as u
import numpy as np

import pygeoid.conventions.constants.iers2010 as iers2010


def test_earth_gm_common_estimate():
    tcg = iers2010.GM_earth_tcg
    tt = iers2010.GM_earth_tt
    assert tcg.unit == tt.unit == u.m**3 / u.s**2
    assert tcg.value == 398_600_441_800_000
    assert tcg.uncertainty == 800_000
    assert tcg.reference == tt.reference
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
