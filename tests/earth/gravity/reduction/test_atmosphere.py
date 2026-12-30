import os

import astropy.units as u
import numpy as np
import pytest
from astropy.constants import G

import pygeoid.earth.gravity.reduction.atmosphere as atm


def test_ussa1976_density():
    fname = os.path.join(os.path.dirname(__file__),
                         'data/ussa1976_density.txt.gz')
    test_heights, test_density = np.loadtxt(fname, unpack=True,
                                            delimiter='\t', skiprows=6, dtype=float)

    test_heights *= u.m
    test_density *= (u.kg / u.m**3)

    density = atm.ussa76_density(test_heights)
    np.testing.assert_almost_equal(density.to('kg / m3').value,
            test_density.value, decimal=5)


def test_ussa_density_grid_and_tabulated_pressures():
    # Replay the one-dimensional PyGeoid calculation before delegation.
    # The 47 km entry belongs to the lower layer. Just above it the
    # printed base pressure (110.90 Pa) differs from continuous pressure.
    heights = np.array([[-5, 0, 11], [47, 47.00001, 84.852]])
    expected = [
        [1.9304659759615757, 1.2249991558877122, 0.36391777591155783],
        [0.0014275182292262157, 0.001427449548179629, 6.957842735369473e-6],
    ]

    density = atm.ussa76_density(heights * u.km)

    assert isinstance(density, u.Quantity)
    assert density.shape == (2, 3) and density.unit == u.kg / u.m**3
    # Allow rounding of the height conversion and the pressure powers.
    np.testing.assert_allclose(density.value, expected, rtol=1e-14)
    for index in np.ndindex(heights.shape):
        scalar = atm.ussa76_density(heights[index] * 1000 * u.m)
        assert scalar.shape == (1,)
        np.testing.assert_allclose(scalar.value[0], density.value[index], rtol=1e-14)


@pytest.mark.parametrize(
    "heights",
    [
        np.array([11, 71], dtype=np.float16) * u.km,
        np.array([-12, 84.852], dtype=np.float32) * u.km,
        u.Quantity([1, 10, 70], u.m, dtype=np.uint16),
    ],
)
def test_ussa_unit_conversion(heights):
    expected = atm.ussa76_density(heights.astype(np.float64))
    np.testing.assert_array_equal(atm.ussa76_density(heights), expected)


def test_ussa_layer_in_centimetres():
    # Conversion via kilometres could move the boundary up by one ulp.
    np.testing.assert_array_equal(
        atm.ussa76_density(4_700_000 * u.cm), atm.ussa76_density(47 * u.km)
    )


def test_ussa_legacy_extrapolation_and_missing_values():
    from astropy.utils.masked import Masked

    heights = Masked([-12000, -6000, np.nan, 90000] * u.m, mask=[0, 0, 0, 1])
    density = atm.ussa76_density(heights)

    # Values below -5 km are a legacy extrapolation. Allow rounding in
    # the power law relative to the original sea-level calculation.
    np.testing.assert_array_equal(density.mask, heights.mask)
    np.testing.assert_allclose(
        density.unmasked.value[:2], [3.3956186057442475, 2.1025919998182627], rtol=1e-14
    )
    assert np.isnan(density.unmasked.value[2])

    with pytest.raises(ValueError, match="84852"):
        atm.ussa76_density([0, np.nextafter(84852.0, np.inf)] * u.m)
    with pytest.raises(u.UnitsError, match="alt_arr"):
        atm.ussa76_density(3 * u.s)
    with pytest.raises(ValueError, match="real"):
        atm.ussa76_density((3 + 1j) * u.m)


def test_iag_default_samples():
    def vacuum(heights):
        assert heights.shape == (10_000,)
        return np.zeros(heights.shape) * u.kg / u.m**3

    correction = atm.iag_atm_corr_sph(vacuum, 0 * u.m, 10 * u.km)

    assert correction.isscalar
    assert correction.unit == u.mGal
    assert correction.value == 0


@pytest.mark.parametrize("samples", [257, 1025])
@pytest.mark.parametrize("height", [0, 2000])
def test_iag_uniform_shell(height, samples):
    density = 1 * u.kg / u.m**3
    thickness = 10_000 * u.m
    station = height * u.m

    def uniform(heights):
        return np.ones(heights.shape) * density

    correction = atm.iag_atm_corr_sph(uniform, station, station + thickness, samples)

    # Expand the difference of the outer and inner sphere volumes, then
    # divide by the squared station radius. For n intervals the trapezoidal
    # error is 4πGρD (D/r)² / (6n²), at most 5.25e-12 mGal here.
    ratio = thickness / (6_378_000 * u.m + station)
    expected = 4 * np.pi * G * density * thickness * (1 + ratio + ratio**2 / 3)
    np.testing.assert_allclose(
        correction.to_value(u.mGal), expected.to_value(u.mGal), rtol=0, atol=1e-10
    )


def test_iag_linear_density():
    def profile(heights):
        # Decrease from 1 kg/m³ at 2 km to zero at 12 km.
        return 100 * (12 - heights.to_value(u.km)) * u.g / u.m**3

    coarse = atm.iag_atm_corr_sph(profile, 2 * u.km, 12 * u.km, samples=17)
    fine = atm.iag_atm_corr_sph(profile, 2000 * u.m, 12_000 * u.m, samples=33)

    # Integrate (1 - x)(1 + qx)² for fractional height x from 0 to 1.
    # The trapezoidal error for this cubic quarters when the step halves.
    q = 10_000 / 6_380_000
    scale = 4 * np.pi * G * (10_000 * u.kg / u.m**2)
    expected = scale.to_value(u.mGal) * (1 / 2 + q / 3 + q**2 / 12)
    coarse_error = expected - coarse.to_value(u.mGal)
    fine_error = expected - fine.to_value(u.mGal)
    assert 0 < fine_error < coarse_error
    # Allow a few binary64 rounding errors in the two differences, in mGal.
    np.testing.assert_allclose(4 * fine_error, coarse_error, rtol=0, atol=2e-15)


def test_iag_rejects_incompatible_density_units():
    def pressure(heights):
        return np.ones(heights.shape) * u.Pa

    with pytest.raises(u.UnitConversionError):
        atm.iag_atm_corr_sph(pressure, 0 * u.m, 10 * u.km, samples=3)


def test_iag_zero_thickness_still_evaluates_the_profile_once():
    calls = []

    def density(heights):
        calls.append(heights)
        return 1 * u.kg / u.m**3

    correction = atm.iag_atm_corr_sph(density, 2 * u.km, 2000 * u.m, samples=3)

    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0].to_value(u.m), [2000, 2000, 2000])
    assert correction.isscalar and correction.unit == u.mGal
    assert correction.value == 0


def test_iag_signed_limits_and_scalar_density():
    # With two endpoints the trapezoid averages their squared radii.
    # Both signs use the radius of the first argument for the correction.
    inner, outer = 6_380_000, 6_390_000
    shell = 2 * np.pi * (outer - inner) * (inner**2 + outer**2) * u.kg

    def uniform(heights):
        return 1000 * u.g / u.m**3

    for h, top, sign, radius in [(2, 12, 1, inner), (12, 2, -1, outer)]:
        result = atm.iag_atm_corr_sph(uniform, h * u.km, top * u.km, samples=2)
        expected = sign * G * shell / (radius * u.m)**2
        # Only conversion to mGal and the order of products differ.
        np.testing.assert_allclose(result.value, expected.to_value(u.mGal), rtol=2e-15)


def test_iag_missing_densities():
    from astropy.utils.masked import Masked

    def profile(heights):
        return Masked([1, 1, 0] * u.kg / u.m**3, mask=[0, 1, 0])

    masked = atm.iag_atm_corr_sph(profile, 0 * u.m, 1 * u.km, samples=3)
    assert masked.mask and masked.isscalar and masked.unit == u.mGal

    missing = atm.iag_atm_corr_sph(
        lambda h: [1, np.nan, 0] * u.kg / u.m**3, 0 * u.m, 1 * u.km, samples=3
    )
    assert np.isnan(missing.value)


def test_iag_unit_conversion_before_sampling():
    def uniform(heights):
        return np.float16(873) * u.g / u.m**3

    result = atm.iag_atm_corr_sph(uniform, np.float32(2000) * u.m, np.float32(2001) * u.m)
    expected = atm.iag_atm_corr_sph(
        lambda h: 0.873 * u.kg / u.m**3, 2000 * u.m, 2001 * u.m
    )
    np.testing.assert_allclose(result.value, expected.value, rtol=2e-15)

    for station, top in [(0.35 * u.m, 35 * u.cm), (1234.56 * u.m, 1.23456 * u.km)]:
        assert atm.iag_atm_corr_sph(uniform, station, top, samples=5).value == 0

    with pytest.raises(u.UnitConversionError):
        atm.iag_atm_corr_sph(lambda h: np.ones(h.shape), 0 * u.m, 1 * u.km)


def test_iag_profile_cannot_move_shells():
    def recentre(heights):
        heights -= heights[0]
        return 1 * u.kg / u.m**3

    station, top = 12 * u.km, 20 * u.km
    result = atm.iag_atm_corr_sph(recentre, station, top, samples=10)
    expected = atm.iag_atm_corr_sph(lambda h: 1 * u.kg / u.m**3, station, top, samples=10)

    assert result == expected


def test_iag_requires_resolved_radii():
    # A 1 nm interval subdivided into four steps cannot be resolved
    # at a radius of 6378 km using binary64.
    with pytest.raises(ValueError, match="increasing"):
        atm.iag_atm_corr_sph(lambda h: 1 * u.kg / u.m**3, 0 * u.m, 1 * u.nm, 5)


def test_iag_masks_and_zero_thickness():
    from astropy.utils.masked import Masked

    def uniform(heights):
        return Masked([1, 1, 1] * u.kg / u.m**3, mask=False)

    expected = atm.iag_atm_corr_sph(lambda h: 1 * u.kg / u.m**3, 0 * u.m, 1 * u.km, 3)
    for station in (0 * u.m, Masked(0 * u.m, mask=False)):
        result = atm.iag_atm_corr_sph(uniform, station, 1 * u.km, 3)
        assert not result.mask and result.unmasked == expected

    hidden = atm.iag_atm_corr_sph(uniform, Masked(0 * u.m, mask=True), 1 * u.km, 3)
    assert hidden.mask
    with pytest.raises(ValueError):
        atm.iag_atm_corr_sph(uniform, 0 * u.m, 1 * u.km, 4)
    missing = atm.iag_atm_corr_sph(lambda h: np.nan * u.kg / u.m**3, 0 * u.m, 0 * u.m)
    assert np.isnan(missing.value)


def test_iag_legacy_standard_profile():
    # The original height-based trapezoid at 257 points, using the
    # printed base pressures. Allow rounding in the radius differences
    # and pressure powers, well below the effect of a 1 km radius change.
    result = atm.iag_atm_corr_sph(
        atm.ussa76_density, 10 * u.km, 84_852 * u.m, samples=257
    )
    np.testing.assert_allclose(result.to_value(u.mGal), 0.22657400925817206, rtol=1e-13)


def test_atm_corr():
    n_samples = 50
    h_min = 0.0
    h_max = 10000
    decimal = 2
    test_heights = np.linspace(h_min, h_max, n_samples) * u.m

    grs80 = atm.grs80_atm_corr_interp(test_heights).to('mGal').value
    pz90 = atm.pz90_atm_corr(test_heights).to('mGal').value
    wenz = atm.wenzel_atm_corr(test_heights).to('mGal').value

    iag = np.array([atm.iag_atm_corr_sph(atm.ussa76_density, hi, 84852*u.m,
        n_samples).to('mGal').value for hi in test_heights])

    np.testing.assert_almost_equal(grs80, pz90, decimal=decimal)
    np.testing.assert_almost_equal(grs80, wenz, decimal=decimal)
    np.testing.assert_almost_equal(grs80, iag, decimal=decimal)
