import numpy as np
import pytest

from pygeoid import u
from pygeoid.models._radial_terms import _radial_terms


def test_derivatives():
    r = 10.0
    v = np.array([4.0, -8.0, 3.0])
    degree = np.array([0, 1, 2])
    d, dd = _radial_terms(degree, v * u.m**2 / u.s**2, r * u.m)
    np.testing.assert_allclose(d.m_as(u.m / u.s**2), [-0.4, 1.6, -0.9], rtol=1e-15)
    np.testing.assert_allclose(dd.m_as(1 / u.s**2), [0.08, -0.48, 0.36], rtol=1e-15)

    def f(x):
        return v * (r / x) ** (degree + 1)

    h = 0.001
    np.testing.assert_allclose(
        dd.magnitude, (f(r + h) - 2 * f(r) + f(r - h)) / h**2, rtol=2e-7
    )
    with pytest.raises(ValueError):
        _radial_terms(degree, v * u.m**2 / u.s**2, 0 * u.m)


def test_paired_radii():
    with pytest.raises(ValueError):
        _radial_terms([0, 1], np.eye(2) * u.m**2 / u.s**2, np.ones((2, 1)) * u.m)
