"""Independent exterior Newtonian integrals for the shared prism model."""

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.gravity import prism_field

BOUNDS = np.array([-10.0, 20.0, 1.0, 41.0, -8.0, 42.0])
DENSITY = 2670 * u.kg / u.m**3


def integrate(bounds, site, density=2670.0, order=16):
    """Integrate Newton's kernel and its first two Cartesian derivatives."""
    nodes, w = np.polynomial.legendre.leggauss(order)
    lo, hi = bounds[::2], bounds[1::2]
    half = (hi - lo) / 2
    xyz = np.stack(np.meshgrid(nodes, nodes, nodes, indexing="ij"), axis=-1)
    offset = (lo + half - site + xyz * half).reshape(-1, 3)
    r = np.linalg.norm(offset, axis=1)
    mass = density * half.prod() * np.einsum("i,j,k->ijk", w, w, w).ravel()
    potential = 6.67430e-11 * mass / r
    g = (potential / r**2) @ offset
    h = 3 * (offset.T * (potential / r**4)) @ offset - np.eye(3) * sum(potential / r**2)
    return potential.sum(), g, h


@pytest.mark.parametrize(
    "site", [[-70, -65, -90], [70, 65, 90], [5, -40, 12], [5, 21, 90], [20, 41, 90]]
)
def test_exterior_prism(site):
    # Check principal arctangents over the footprint and the finite
    # logarithmic difference on the extension of an edge.
    v, g, h = integrate(BOUNDS, site)
    for a, b in zip((v, g, h), integrate(BOUNDS, site, order=24), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-11, atol=2e-21)

    p = prism_field(BOUNDS * u.m, np.asarray(site) * u.m, density=DENSITY)
    np.testing.assert_allclose(p.potential.m_as(u.m**2 / u.s**2), v, rtol=2e-11)
    np.testing.assert_allclose(
        p.acceleration.m_as(u.m / u.s**2), g, rtol=2e-11, atol=2e-19
    )
    # The Hessian differentiates the acceleration of positive potential.
    np.testing.assert_allclose(p.hessian.m_as(u.s**-2), h, rtol=2e-11, atol=2e-20)


def test_laplace_symmetry_and_invariants():
    axis = np.linspace(-1000, 1000, 24)
    axis = axis[(axis < 0) | (axis > 100)]
    grid = np.stack(np.meshgrid(axis, axis, axis), axis=-1)
    bounds = np.array([0, 100] * 3) * u.m
    field = prism_field(bounds, grid * u.m, density=DENSITY)
    h = field.hessian.m_as(u.s**-2)
    np.testing.assert_allclose(h, h.swapaxes(-1, -2), rtol=0, atol=1e-21)
    np.testing.assert_allclose(field.invariants[0].magnitude, 0, rtol=0, atol=1e-20)
    # The second invariant includes all three distinct mixed partials.
    a = prism_field(bounds, [150, 275, 425] * u.m, density=DENSITY)
    x, y, z = np.linalg.eigvalsh(a.hessian.magnitude)
    np.testing.assert_allclose(
        a.invariants[1].magnitude, x * y + x * z + y * z, rtol=1e-14
    )
    np.testing.assert_allclose(a.invariants[2].magnitude, x * y * z, rtol=2e-14)

    for point in ([50, 50, 50], [100, 100, 0]):
        with pytest.raises(ValueError, match="within"):
            prism_field(bounds, point * u.m, density=DENSITY)


def test_permanent_degree_two_potential():
    import astropy.units as u

    from pygeoid.earth.tides.permanent import PermanentTide
    from pygeoid.geometry import Position

    # The implementation leaves the abstract Cartesian differential undefined.
    class ScalarTide(PermanentTide):
        def _differential(self, *args, **kwargs):
            raise NotImplementedError

    t = ScalarTide(love={"l": 0.08, "h": 0.6, "k": 0.3})
    site = Position.from_spherical([0, 30, -30, 90], 0, 6378137 * u.m)
    # A' P2(sin phi) with A'=-1.9444 m²/s². The potential scales as r².
    v = np.array([0.9722, 0.24305, 0.24305, -1.9444])
    np.testing.assert_allclose(t.potential(site).value, v, rtol=2e-15)
    np.testing.assert_allclose(
        t.gravity(site).value, -2 * v / 6378137 * 1.1563, rtol=2e-15
    )
    north = -2.9166 * np.sqrt(3) / 2 * 0.08 / 10
    np.testing.assert_allclose(
        t.displacement(site, gravity=10 * u.m / u.s**2).value,
        [[0, north, -north, 0], 0.6 * v / 10],
        rtol=2e-15,
        atol=1e-17,
    )

    high = Position.from_spherical(0, 0, 2 * 6378137 * u.m)
    np.testing.assert_allclose(t.potential(high).value, 4 * v[0], rtol=2e-15)
    # Historical deformation uses the latitude derivative. kV at the
    # equator would be 0.29166 m²/s² with this Love number.
    assert t.deformation_potential(site).value[0] == 0
