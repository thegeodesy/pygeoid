"""Check the signed spherical kernels and planar cell means independently."""

import numpy as np
import pytest
from thegeodesy import u

from pygeoid.bvp import (
    inverse_vening_meinesz_kernel,
    planar_kernel,
    stokes_kernel,
    vening_meinesz_kernel,
)


def test_stokes_and_angular_derivatives():
    # At the antipode both derivatives vanish. S(pi) = 1 + 3 log 2.
    psi = np.array([0.001, 0.25, 0.75, 1]) * np.pi
    np.testing.assert_allclose(
        stokes_kernel(180 * u.deg), 1 + 3 * np.log(2), rtol=2e-15
    )
    assert vening_meinesz_kernel(180 * u.deg) == 0
    assert inverse_vening_meinesz_kernel(180 * u.deg) == 0

    # Differentiate the closed forms by complex steps, including both
    # sides of the zero of the inverse kernel. No real subtraction.
    step = 1e-20
    z = psi + step * 1j
    s = np.sin(z / 2)
    direct = 1 + 1 / s - 6 * s - np.cos(z) * (5 + 3 * np.log(s + s * s))
    inverse = 1 / s + 3 * np.log(s) - np.log(1 + s)
    for expected, kernel in (
        (direct, vening_meinesz_kernel),
        (inverse, inverse_vening_meinesz_kernel),
    ):
        np.testing.assert_allclose(
            kernel(psi * u.rad), expected.imag / step, rtol=4e-15, atol=2e-15
        )

    tiny = 1e-10
    np.testing.assert_allclose(tiny * stokes_kernel(tiny * u.rad), 2, rtol=4e-9)
    for kernel in (vening_meinesz_kernel, inverse_vening_meinesz_kernel):
        np.testing.assert_allclose(tiny**2 * kernel(tiny * u.rad), -2, rtol=2e-10)


@pytest.mark.parametrize(
    "kernel", [stokes_kernel, vening_meinesz_kernel, inverse_vening_meinesz_kernel]
)
def test_whole_domain(kernel):
    for bad in (0, -1, 181, np.nan, np.inf):
        with pytest.raises(ValueError):
            kernel([10, bad] * u.deg)
    for bad in (1, 1 * u.m, 1 * u.dimensionless):
        with pytest.raises((ValueError, TypeError)):
            kernel(bad)


@pytest.mark.parametrize("east, north", [(3, 2), (-3, 2), (-1, -3), (0, 3), (3, 0)])
def test_planar_quadrature(east, north):
    # A 2 by 1 metre cell, including a cell with one edge on an axis.
    nodes, w = np.polynomial.legendre.leggauss(24)
    x = east + nodes
    y = north + nodes[:, None] / 2
    r = np.hypot(x, y)
    bounds = [200, 100] * u.cm

    def mean(z):
        return w @ z @ w / 4

    stokes = planar_kernel(east * u.m, north * u.m, cell=bounds)
    xi, eta = planar_kernel(
        east * u.m, north * u.m, kernel="vening-meinesz", cell=bounds
    )
    # Rounding in the edge differences is amplified by division by area.
    for val, expected, unit in (
        (stokes, 2 / r, u.m**-1),
        (xi, -2 * y / r**3, u.m**-2),
        (eta, -2 * x / r**3, u.m**-2),
    ):
        np.testing.assert_allclose(
            val.m_as(unit), mean(expected), rtol=4e-14, atol=2e-15
        )


def test_inner_zone():
    cell = [2, 2] * u.m
    s = planar_kernel(0 * u.m, 0 * u.m, cell=cell)
    np.testing.assert_allclose(s.m_as(u.m**-1), 4 * np.arcsinh(1), rtol=3e-15)
    for kernel, factor in (
        ("stokes", 2),
        ("hotine", 2),
        ("eotvos", 2),
        ("green-molodensky", 6),
        ("tidal-displacement", np.sqrt(2)),
        ("gravity-otl", -0.5),
    ):
        z = planar_kernel([3, 0] * u.m, [4, 1] * u.m, kernel=kernel)
        np.testing.assert_allclose(z.m_as(u.m**-1), [factor / 5, factor], rtol=2e-15)
    for kernel in ("vening-meinesz", "inverse-vening-meinesz"):
        with pytest.raises(ValueError):
            planar_kernel(1 * u.m, 0 * u.m, cell=cell, kernel=kernel)
        xi, eta = planar_kernel(3 * u.m, 4 * u.m, kernel=kernel)
        np.testing.assert_allclose(
            [xi.m_as(u.m**-2), eta.m_as(u.m**-2)], [-8 / 125, -6 / 125], rtol=2e-15
        )
    for options in (
        dict(kernel="unknown"),
        dict(cell=[1, 0] * u.m),
        dict(cell=[1] * u.m),
        {},
    ):
        with pytest.raises(ValueError):
            planar_kernel(0 * u.m, 0 * u.m, **options)


def test_small_and_corner_cells():
    cell = [1e-9, 2e-9] * u.m
    args = (3 * u.m, 4 * u.m)
    s = planar_kernel(*args, cell=cell)
    xi, eta = planar_kernel(*args, cell=cell, kernel="vening-meinesz")
    np.testing.assert_allclose(s.m_as(u.m**-1), 2 / 5, rtol=3e-15)
    np.testing.assert_allclose(
        [xi.m_as(u.m**-2), eta.m_as(u.m**-2)], [-8 / 125, -6 / 125], rtol=3e-15
    )
    corner = planar_kernel(1 * u.m, 1 * u.m, cell=[2, 2] * u.m)
    np.testing.assert_allclose(corner.m_as(u.m**-1), 2 * np.arcsinh(1), rtol=3e-15)


def test_angular_and_length_rounding():
    for psi in (10800 * u.arcminute, 200 * u.gradian, np.pi * u.rad):
        assert vening_meinesz_kernel(psi) == 0
    with pytest.raises(ValueError, match="origin"):
        planar_kernel(35 * u.cm, 0 * u.m, kernel="vening-meinesz", cell=[0.7, 1] * u.m)


@pytest.mark.parametrize("kernel", ["vening-meinesz", "inverse-vening-meinesz"])
def test_signed_source_gradient(kernel):
    # Integer centimetres are exact in float32. Convert before rounding to metres.
    east = u.Quantity(np.array([-7, 7], dtype=np.float32), u.cm)
    north = u.Quantity(np.float32(240), u.mm)

    xi, eta = planar_kernel(east, north, kernel=kernel)

    # The 7-24-25 triangle gives r = 0.25 m. Allow a few float64 rounding steps.
    np.testing.assert_allclose(xi.m_as(u.m**-2), [-30.72, -30.72], rtol=3e-15)
    np.testing.assert_allclose(eta.m_as(u.m**-2), [8.96, -8.96], rtol=3e-15)
