import numpy as np
import pytest

from pygeoid import u
from pygeoid.models._plumb_angles import _plumb_angles


@pytest.mark.parametrize("theta", [0.0, 1e-12, 0.3])
def test_rotated_direction(theta):
    g = np.array([-10 * np.sin(theta), 0, 10 * np.cos(theta)]) * u.m / u.s**2
    result = _plumb_angles(g)
    assert result.north.m_as(u.rad) == pytest.approx(theta, abs=1e-16)
    assert result.east.m_as(u.rad) == 0
    assert result.total.m_as(u.rad) == pytest.approx(theta, abs=1e-16)
    np.testing.assert_allclose(
        result.up, [np.sin(theta), 0, -np.cos(theta)], atol=2e-16
    )
    for invalid in ([0, 0, 0], [0, 0, -1]):
        with pytest.raises(ValueError):
            _plumb_angles(np.array(invalid) * u.m / u.s**2)


def test_unsigned_input():
    v = np.array([1, 0, 2], dtype=np.uint8)
    result = _plumb_angles(u.Quantity(v, u.m / u.s**2))
    assert result.north.magnitude == pytest.approx(-np.arctan(0.5))
