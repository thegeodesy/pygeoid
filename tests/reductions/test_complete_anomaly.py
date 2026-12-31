import numpy as np
import pytest
from thegeodesy import u

from pygeoid.reductions._complete_anomaly import _complete_anomaly


def test_anomaly():
    r = np.array([2.0, 4.0])
    n = np.arange(3)
    a = np.array([2.0, 3.0, 4.0])
    b = np.array([1.0, 2.0, 3.0])
    A = a / r[:, None] ** (n + 1)
    B = b / r[:, None] ** (n + 1)
    unit = u.m**2 / u.s**2
    g, t, d = _complete_anomaly(A * unit, B * unit, degrees=n, radius=r * u.m)
    expected = (-A[:, 0] + A[:, 2]) / r
    np.testing.assert_allclose(g.m_as(u.m / u.s**2), expected)
    eps = 1e-5
    deriv = (
        np.sum(b / (r[:, None] - eps) ** (n + 1), axis=-1)
        - np.sum(b / (r[:, None] + eps) ** (n + 1), axis=-1)
    ) / (2 * eps)
    np.testing.assert_allclose(t.m_as(u.m / u.s**2), deriv, rtol=1e-9)
    np.testing.assert_allclose((d + t).magnitude, g.magnitude)
    with pytest.raises(ValueError, match="positive"):
        _complete_anomaly(A * unit, B * unit, degrees=n, radius=[0, 4] * u.m)
    with pytest.raises(ValueError, match="support"):
        _complete_anomaly(A * unit, B[:, :2] * unit, degrees=n, radius=r * u.m)


def test_real_complete_support():
    unit = u.m**2 / u.s**2
    a = np.array([1.0, 2.0, 3.0]) * unit
    g, t, d = _complete_anomaly(a, 0 * a, degrees=[0, 1, 2], radius=2 * u.m)
    assert g == d and t.magnitude == 0
    for invalid in (
        a * 1j,
        u.Quantity(np.ma.array([1.0, 2.0, 3.0], mask=[0, 1, 0]), unit),
    ):
        with pytest.raises(ValueError):
            _complete_anomaly(invalid, a, degrees=[0, 1, 2], radius=2 * u.m)
