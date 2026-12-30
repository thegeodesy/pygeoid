"""Astropy inputs, defaults and return types supported by PyGeoid 0.0.6."""

import math

import numpy as np
import pytest
from astropy import units as u
from astropy.constants import G
from astropy.uncertainty import Distribution
from astropy.utils.masked import Masked
from numpy.testing import assert_allclose, assert_array_equal

from pygeoid import reductions
from pygeoid import u as shared
from pygeoid.earth.gravity.reduction import atmosphere, topography


def test_density_scalar_and_vector():
    sea_level = atmosphere.ussa76_density()
    scalar = atmosphere.ussa76_density(1.5 * u.km)
    vector = atmosphere.ussa76_density([0, 1500] * u.m)

    for density in (sea_level, scalar, vector):
        assert isinstance(density, u.Quantity)
        assert density.unit == u.kg / u.m**3
    assert sea_level.shape == scalar.shape == (1,)
    assert vector.shape == (2,)
    assert_array_equal(vector.value, [sea_level.value[0], scalar.value[0]])


def test_custom_density_receives_the_whole_height_grid():
    def density(heights):
        assert isinstance(heights, u.Quantity)
        assert_array_equal(heights.to_value(u.m), [500, 1000, 1500])
        return [1000, 0, 0] * u.g / u.m**3

    correction = atmosphere.iag_atm_corr_sph(density, 0.5 * u.km, 1500 * u.m, samples=3)

    # Only the lower endpoint contributes, so its radius cancels. Its
    # trapezoidal weight is half the 500 m step, giving 250 kg/m².
    expected = 4 * math.pi * G * (250 * u.kg / u.m**2)
    assert isinstance(correction, u.Quantity)
    assert correction.isscalar
    assert correction.unit == u.mGal
    assert_allclose(correction.value, expected.to_value(u.mGal), rtol=2e-15)


def test_packaged_grs80_table_from_an_unrelated_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    heights = [[0, 0.25, 1.25], [9.5, 21, 40]] * u.km

    correction = atmosphere.grs80_atm_corr_interp(heights)

    assert isinstance(correction, u.Quantity)
    assert correction.shape == heights.shape
    assert correction.unit == u.mGal
    # Table knots and linear midpoints, allowing for binary64 rounding.
    expected = [[0.87, 0.845, 0.75], [0.25, 0.04, 0]]
    assert_allclose(correction.value, expected, rtol=0, atol=2e-16)


@pytest.mark.parametrize(
    "correction", [atmosphere.pz90_atm_corr, atmosphere.wenzel_atm_corr]
)
def test_empirical_corrections_in_milligal(correction):
    scalar = correction(1.5 * u.km)
    vector = correction([1500, 2000] * u.m)

    assert isinstance(scalar, u.Quantity) and isinstance(vector, u.Quantity)
    assert scalar.isscalar and vector.shape == (2,)
    assert scalar.unit == vector.unit == u.mGal
    # Allow rounding between scalar and vectorised exponentiation.
    assert_allclose(scalar.value, vector.value[0], rtol=2e-15)


@pytest.mark.parametrize(
    "kind", ["nearest", "zero", "slinear", "quadratic", "cubic", 3]
)
def test_legacy_interpolation_and_extrapolation(kind):
    km = [-0.25, 0.25, 21.0, 43.0]
    adapter = atmosphere.grs80_atm_corr_interp(km * u.km, kind)
    correction = reductions.grs80_atmospheric_correction(km * shared.km, kind=kind)

    assert_array_equal(adapter.to_value(u.mGal), correction.magnitude)


def test_legacy_negative_heights():
    assert_allclose(atmosphere.wenzel_atm_corr(-1 * u.km).value, 0.97656, rtol=2e-15)
    with pytest.warns(RuntimeWarning, match="invalid value"):
        result = atmosphere.pz90_atm_corr([-1, 0] * u.m)

    assert_array_equal(result.to_value(u.mGal), [np.nan, 0.87])


@pytest.mark.parametrize(
    "correction", [atmosphere.wenzel_atm_corr, atmosphere.pz90_atm_corr]
)
def test_astropy_array_subclasses(correction):
    values = np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]], dtype=np.float32) * u.km
    mask = [[False, True, False], [True, False, True]]

    plain = correction(values)
    masked = correction(Masked(values, mask=mask))
    samples = correction(Distribution(values))

    assert plain.dtype == masked.dtype == samples.dtype == np.float32
    assert_array_equal(masked.mask, mask)
    assert_array_equal(masked.unmasked, plain)
    assert_array_equal(samples.distribution, plain)


@pytest.mark.parametrize(
    ("attraction", "effective_height"),
    [
        (topography.bouguer_plate, 2000),
        # Radial attraction divided by 2πGρ from integrating a 2 km thick
        # cap with base radius 6371 km and surface arc length 166.735 km.
        (topography.spherical_bouguer_cap, 2013.548349457),
    ],
)
def test_bouguer_defaults(attraction, effective_height):
    scalar = attraction(2 * u.km)
    vector = attraction([1000, 2000] * u.m, 2.67 * u.g / u.cm**3)

    expected = 2 * math.pi * G * (2670 * u.kg / u.m**3) * (effective_height * u.m)
    assert isinstance(scalar, u.Quantity) and isinstance(vector, u.Quantity)
    assert scalar.isscalar and vector.shape == (2,)
    assert scalar.unit == vector.unit == u.mGal
    # Allow for the rounded effective height and cancellation in the cap formula.
    assert_allclose(
        [scalar.value, vector.value[1]], expected.to_value(u.mGal), rtol=0, atol=1e-9
    )
