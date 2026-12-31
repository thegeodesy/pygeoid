import numpy as np
from thegeodesy import u

from pygeoid.models._topographic_samples import _topographic_samples


def test_cell():
    y = np.array([-1, 1]) * u.deg
    x = np.array([0, 2]) * u.deg
    z = np.array([[0.0, 4.0], [2.0, 10.0]])
    kw = dict(
        registration="node", periodic=False, missing=[[False, False], [False, False]]
    )

    def sample(y, x, z, kw):
        return _topographic_samples(
            y, x, z * u.m, [0, -1, 2, -2] * u.deg, [1, 0, 1, 1] * u.deg, **kw
        )

    h, m = sample(y, x, z, kw)
    np.testing.assert_array_equal(h.magnitude[:2], [4, 0])
    np.testing.assert_array_equal(m, [False, False, True, True])
    h2, m2 = sample(y[::-1], x[::-1], z[::-1, ::-1], kw)
    np.testing.assert_array_equal(h2.magnitude, h.magnitude)
    _, m = sample(y, x, z, kw | {"missing": [[False, False], [False, True]]})
    np.testing.assert_array_equal(m, [True, False, True, True])


def test_periodic():
    y = [-90, 90] * u.deg
    x = [0, 180, 360] * u.deg
    h, m = _topographic_samples(
        y,
        x,
        [[1, 1, 1], [2, 2, 2]] * u.m,
        [-90, 90, 0] * u.deg,
        [-1, 361, 360] * u.deg,
        registration="node",
        periodic=True,
        missing=np.zeros((2, 3), bool),
    )
    np.testing.assert_array_equal(h.magnitude, [1, 2, 1.5])
    assert not m.any()


def test_poles_and_seams():
    import pytest

    def sample(values):
        return _topographic_samples(
            [0, 90] * u.deg,
            [0, 180, 360] * u.deg,
            values * u.m,
            90 * u.deg,
            0 * u.deg,
            registration="node",
            periodic=True,
            missing=np.zeros((2, 3), bool),
        )

    with pytest.raises(ValueError, match="pole"):
        sample([[1, 2, 1], [1, 2, 1]])
    with pytest.raises(ValueError, match="seam"):
        sample([[1, 2, 3], [1, 1, 1]])
    with pytest.raises(ValueError):
        sample(np.ones((2, 3), complex))


def test_fractional_bilinear_polynomial():
    # h(u,v)=2+3u-4v+5uv, at u=1/4 and v=3/4.
    value, invalid = _topographic_samples(
        [20, 24] * u.deg,
        [10, 12] * u.deg,
        [[2, 5], [-2, 6]] * u.m,
        23 * u.deg,
        10.5 * u.deg,
        registration="node",
        periodic=False,
        missing=np.zeros((2, 2), bool),
    )
    assert not invalid and value.m_as(u.m) == 11 / 16
