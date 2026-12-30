"""Independent controls for station-level atmospheric gravity corrections."""

from decimal import Decimal

import numpy as np
import pytest

from pygeoid import u
from pygeoid.reductions import (
    grs80_atmospheric_correction,
    pz90_atmospheric_correction,
    wenzel_atmospheric_correction,
)


def test_grs80_table(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # Moritz (2000), section 5. Check both columns of the printed table
    # independently of the file layout and its changes in height interval.
    km = [i / 2 for i in range(20)] + list(range(10, 21))
    km += [22, 24, 26, 28, 30, 32, 34, 37, 40]
    hundredths = [87, 82, 77, 73, 68, 64, 60, 57, 53, 50]
    hundredths += [47, 44, 41, 38, 36, 33, 31, 29, 27, 25]
    hundredths += [23, 20, 17, 14, 12, 10, 9, 8, 6, 5]
    hundredths += [5, 3, 2, 2, 1, 1, 1, 0, 0, 0]

    correction = grs80_atmospheric_correction(km * u.km)

    assert correction.units == u.mGal
    np.testing.assert_array_equal(correction.magnitude, np.array(hundredths) / 100)


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("linear", [0.895, 0.845, 0.04, 0.0]),
        ("nearest", [0.87, 0.87, 0.05, 0.0]),
        ("nearest-up", [0.87, 0.82, 0.03, 0.0]),
        ("previous", [np.nan, 0.87, 0.05, 0.0]),
        ("next", [0.87, 0.82, 0.03, np.nan]),
        ("zero", [0.87, 0.87, 0.05, 0.0]),
        ("slinear", [0.895, 0.845, 0.04, 0.0]),
        (
            "quadratic",
            [
                0.894093908516138,
                0.845302030494621,
                0.041672378636215,
                -0.004212902296091,
            ],
        ),
        (
            "cubic",
            [
                0.888234359753148,
                0.846353128049370,
                0.042026447640470,
                -0.035457452609585,
            ],
        ),
    ],
)
def test_grs80_interpolation_and_extrapolation(kind, expected):
    # For orders k=2,3 solve for the polynomial and (h-knot)_+**k
    # coefficients through all 40 points in 78-digit decimal arithmetic.
    # Knots are adjacent midpoints except the first and last (k=2),
    # or the data heights excluding two at each end (k=3).
    km = [-0.25, 0.25, 21.0, 43.0]
    result = grs80_atmospheric_correction(km * u.km, kind=kind)

    # Allow 0.5e-15 mGal for the decimals above plus binary64 spline rounding.
    np.testing.assert_allclose(result.magnitude, expected, atol=2e-15, rtol=0)
    splines = ("zero", "slinear", "quadratic", "cubic")
    if kind in splines:
        order = splines.index(kind)
        by_order = grs80_atmospheric_correction(km * u.km, order)
        np.testing.assert_array_equal(by_order.magnitude, result.magnitude)


def test_wenzel_polynomial():
    # Exact decimal values from Zahorec et al. (2021), equation (6).
    # Squaring the non-zero heights as int16 would overflow.
    h = np.array([[-1000, 0, 1500], [2000, 3000, 10000]], dtype=np.int16)
    expected = [[0.97656, 0.874, 0.73351], [0.69024, 0.60904, 0.24]]

    correction = wenzel_atmospheric_correction(h * u.m)

    # Allow rounding of the three individual terms and their sum.
    np.testing.assert_allclose(correction.magnitude, expected, atol=4e-16, rtol=0)


def test_pz90_power_and_sign():
    # Jiang et al. (2020), equation (11), with H in kilometres. Evaluate
    # the non-negative branch using decimal logarithms and exponentials.
    expected = [0.87]
    for km in ("0.125", "1", "1.5", "8", "35"):
        power = (Decimal("1.047") * Decimal(km).ln()).exp()
        expected.append(float(Decimal("0.87") * (Decimal("-0.116") * power).exp()))

    correction = pz90_atmospheric_correction([0, 125, 1000, 1500, 8000, 35000] * u.m)

    # At 35 km the exponent is about -4.8. Allow the relative error
    # amplified by the exponential and the rounding of the coefficient.
    np.testing.assert_allclose(correction.magnitude, expected, atol=0, rtol=3e-15)


def test_pz90_negative_height():
    with pytest.warns(RuntimeWarning, match="invalid value"):
        result = pz90_atmospheric_correction([-1, 0, 1] * u.m)

    assert np.isnan(result.magnitude[0])
    assert result.magnitude[1] == 0.87
    assert 0 < result.magnitude[2] < 0.87


@pytest.mark.parametrize(
    "correction",
    [
        grs80_atmospheric_correction,
        wenzel_atmospheric_correction,
        pz90_atmospheric_correction,
    ],
)
def test_pint_inputs(correction):
    heights = np.array([[0, 500, 1500], [250, 5000, 12000]])
    result = correction(heights * u.m)

    assert isinstance(result, u.Quantity)
    assert result.units == u.mGal
    assert result.shape == heights.shape
    for index, metres in np.ndenumerate(heights):
        point = correction(metres / 1000 * u.km)
        assert point.shape == ()
        # Scalar and vector power and exponential can round differently.
        np.testing.assert_allclose(point.magnitude, result.magnitude[index], rtol=2e-15)

    with pytest.raises(TypeError, match="shared"):
        correction(1.5)
    with pytest.raises(ValueError, match="convert"):
        correction(1 * u.s)
    with pytest.raises(ValueError, match="length"):
        correction(1 * u.m / u.rad)
    with pytest.raises(ValueError, match="finite"):
        correction([1, np.nan] * u.km)
    with pytest.raises(ValueError, match="real"):
        correction(1j * u.km)
    with pytest.raises(ValueError, match="unmasked"):
        correction(u.Quantity(np.ma.array([1, 2], mask=[True, False]), u.m))
