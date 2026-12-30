"""Check signed Bouguer attractions and LaFehr's tabulated curvature correction."""

from pathlib import Path

import astropy.units as u
import numpy as np
import pytest
from astropy.constants import G
from astropy.uncertainty import Distribution
from astropy.utils.masked import Masked

from pygeoid.earth.gravity.reduction import topography as topo


@pytest.fixture(params=[topo.bouguer_plate, topo.spherical_bouguer_cap])
def attraction(request):
    return request.param


def test_default_density(attraction):
    result = attraction(1000 * u.m)

    assert isinstance(result, u.Quantity)
    assert result.unit == u.mGal
    assert result.isscalar
    expected = attraction(1 * u.km, 2.67 * u.g / u.cm**3)
    np.testing.assert_allclose(result.value, expected.value, rtol=1e-14)


def test_signed_attraction(attraction):
    heights = [-1, 0, 1] * u.km
    density = np.array([[2.3], [2.67]]) * u.g / u.cm**3

    result = attraction(heights, density)

    plate = (2 * np.pi * G * density * heights).to_value(u.mGal)
    if attraction is topo.bouguer_plate:
        # Only unit conversion and multiplication round-off.
        np.testing.assert_allclose(result.value, plate, rtol=1e-14)
    else:
        # Pre-refactor LaFehr continuation at 2670 kg/m³ and CODATA 2022 G.
        # Allow cancellation in the old closed form, in mGal.
        cap = np.array([-113.78750028837435, 0, 113.0804554506197])
        expected = cap * (density.value / 2.67) * (G.si.value / 6.67430e-11)
        np.testing.assert_allclose(result.value, expected, rtol=0, atol=1e-9)
    assert result.shape == (2, 3)
    assert np.all(result[:, 1].value == 0)


def test_unit_conversion_and_missing_values(attraction):
    heights = np.array([0.25, 1.25, np.nan], dtype=np.float16) * u.km
    density = np.float16(2.5) * u.g / u.cm**3

    result = attraction(heights, density)

    # 2.5 g/cm³ is exactly 2500 kg/m³. Convert before rounding in float16.
    expected = attraction([250, 1250] * u.m, 2500 * u.kg / u.m**3)
    np.testing.assert_allclose(result.value[:2], expected.value, rtol=1e-14)
    assert np.isnan(result.value[2])
    assert attraction(heights[:0], density).shape == (0,)
    assert attraction(1 * u.km, 0 * u.kg / u.m**3).value == 0


def test_masked_inputs(attraction):
    height = Masked([1, np.nan, -1] * u.km, mask=[False, True, False])
    density = Masked([[2670], [np.nan]] * u.kg / u.m**3, mask=[[False], [True]])

    result = attraction(height, density)

    np.testing.assert_array_equal(result.mask, [[False, True, False], [True] * 3])
    expected = attraction([1000, -1000] * u.m)
    np.testing.assert_allclose(
        result.unmasked[0, ::2].value, expected.value, rtol=1e-14
    )


def test_distribution(attraction):
    heights = [-1, 0, 1] * u.km
    densities = [2.3, 2.67] * u.g / u.cm**3

    result = attraction(Distribution(heights), densities)

    assert isinstance(result, Distribution)
    assert result.shape == (2,)
    assert result.unit == u.mGal
    expected = attraction(heights.to(u.m), densities[:, None].to(u.kg / u.m**3))
    np.testing.assert_allclose(result.distribution.value, expected.value, rtol=1e-14)


def test_bullard_b():
    # LaFehr (1991), Geophysics 56, 1179–1184, doi:10.1190/1.1443138.
    table = Path(__file__).parent / "data" / "Bullard_B_correction.txt"
    heights, correction = np.loadtxt(table, unpack=True, skiprows=6)

    plate = topo.bouguer_plate(heights * u.m)
    cap = topo.spherical_bouguer_cap(heights * u.m)

    # Retain the historical two-decimal comparison against the published table.
    np.testing.assert_almost_equal(
        (cap - plate).to_value(u.mGal), correction, decimal=2
    )
