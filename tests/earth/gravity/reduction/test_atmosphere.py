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
