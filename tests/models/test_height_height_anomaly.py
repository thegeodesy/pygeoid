import numpy as np
import pytest

from pygeoid import u
from pygeoid.models._height_anomaly import _height_anomaly


def test_bruns():
    # W(h)=GM/(R+h)+T, U0=GM/R. Solve the inverse analytically.
    R, GM, T = 6e6, 3.6e14, 0.01
    gamma = GM / R**2
    result = _height_anomaly(T * u.m**2 / u.s**2, gamma * u.m / u.s**2)
    exact = R * T / (GM / R - T)
    assert result.total.m_as(u.m) == pytest.approx(exact, rel=2e-10)
    assert (
        _height_anomaly(0 * u.m**2 / u.s**2, gamma * u.m / u.s**2).total.magnitude == 0
    )
    assert (
        _height_anomaly(
            T * u.m**2 / u.s**2, gamma * u.m / u.s**2, datum=-T * u.m**2 / u.s**2
        ).total.magnitude
        == 0
    )
    for bad in (0, -1, np.nan):
        with pytest.raises(ValueError):
            _height_anomaly(T * u.m**2 / u.s**2, bad * u.m / u.s**2)


def test_same_site_support_and_integer_sum():
    unit = u.m**2 / u.s**2
    gravity = u.m / u.s**2
    t = u.Quantity(np.array([250, 1], dtype=np.uint8), unit)
    d = u.Quantity(np.array([10, 1], dtype=np.uint8), unit)
    result = _height_anomaly(t, 2 * gravity, datum=d)
    np.testing.assert_array_equal(result.total.magnitude, [130, 1])
    without = _height_anomaly(t, 2 * gravity)
    np.testing.assert_array_equal(without.datum.magnitude, [0, 0])
    with pytest.raises(ValueError):
        _height_anomaly(t, np.ones((2, 1)) * gravity)
