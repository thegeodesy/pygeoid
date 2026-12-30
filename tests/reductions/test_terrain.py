"""Control the planar terrain weight without a density or height factor."""

import numpy as np
import pytest
from thegeodesy import u

from pygeoid.reductions import terrain_kernel


def test_terrain_cells():
    np.testing.assert_allclose(
        terrain_kernel(300 * u.cm, 4 * u.m).m_as(u.m**-3), 1 / 125
    )
    nodes, w = np.polynomial.legendre.leggauss(24)
    east = np.array([3, -1, 0, -3, 2])
    north = np.array([0, 3, -3, -1, 0.5])
    actual = terrain_kernel(east * u.m, north * u.m, cell=[2, 1] * u.m)
    expected = [
        w @ np.hypot(x + nodes, y + nodes[:, None] / 2) ** -3 @ w / 4
        for x, y in zip(east, north, strict=True)
    ]
    np.testing.assert_allclose(actual.m_as(u.m**-3), expected, rtol=4e-14)


def test_invalid_or_singular_cell():
    for x, y in ((0, 0), (1, 1), (0, -1)):
        with pytest.raises(ValueError):
            terrain_kernel(x * u.m, y * u.m, cell=[2, 2] * u.m)
    for cell in (None, [0, 1] * u.m, [1] * u.m):
        with pytest.raises(ValueError):
            terrain_kernel(0 * u.m, 0 * u.m, cell=cell)


def test_small_terrain_cell():
    # The relative correction to the point value is O((width/r)²).
    cell = [1e-9, 2e-9] * u.m
    y = terrain_kernel(3 * u.m, 4 * u.m, cell=cell)
    np.testing.assert_allclose(y.m_as(u.m**-3), 1 / 125, rtol=3e-15)


def test_contact_in_mixed_units():
    for x, width in [(35 * u.cm, 0.7), (u.Quantity(np.float32(7), u.cm), 0.14)]:
        with pytest.raises(ValueError, match="origin"):
            terrain_kernel(x, 0 * u.m, cell=[width, 1] * u.m)


def test_mixed_unit_terrain_mean():
    east = u.Quantity(np.float32(-7), u.cm)
    north = u.Quantity(np.float32(240), u.mm)
    cell = u.Quantity(np.array([14, 9], dtype=np.float32), u.cm)

    actual = terrain_kernel(east, north, cell=cell)

    # Integrate in metres independently, allowing for quadrature round-off.
    nodes, w = np.polynomial.legendre.leggauss(24)
    r = np.hypot(-0.07 + 0.07 * nodes, 0.24 + 0.045 * nodes[:, None])
    np.testing.assert_allclose(actual.m_as(u.m**-3), w @ r**-3 @ w / 4, rtol=4e-14)
