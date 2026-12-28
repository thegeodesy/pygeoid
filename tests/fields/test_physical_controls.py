"""Physical controls independent of the legacy field hierarchy."""

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import CartesianRepresentation

from pygeoid.earth.gravity.centrifugal import Centrifugal
from pygeoid.earth.tides.permanent import PermanentTide
from pygeoid.fields.potential.prisms import Prism
from pygeoid.geometry import Position
from pygeoid.geometry.coordinates.local import LocalCoordinates

BOUNDS = np.array([-10.0, 20.0, 1.0, 41.0, -8.0, 42.0])
PRISM = Prism(BOUNDS * u.m, density=2670 * u.kg / u.m**3)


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


@pytest.mark.parametrize("site", [[-70, -65, -90], [70, 65, 90], [5, -40, 12]])
def test_exterior_prism(site):
    # Compare quadrature orders to resolve the much smaller mixed derivatives.
    v, g, h = integrate(BOUNDS, site)
    for a, b in zip((v, g, h), integrate(BOUNDS, site, order=24), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-11, atol=2e-21)

    point = LocalCoordinates(np.asarray(site) * u.m)
    # Allow for cancellation between eight corner contributions.
    np.testing.assert_allclose(PRISM.potential(point).value, v, rtol=2e-11)
    np.testing.assert_allclose(
        PRISM.differential(point).d_xyz.value, g, rtol=2e-11, atol=2e-19
    )
    # Historical convention is the negative of the Hessian of positive V.
    np.testing.assert_allclose(PRISM.hessian(point).value, -h, rtol=2e-11, atol=2e-20)


@pytest.mark.parametrize("site", [[5, 21, 90], [20, 41, 90]])
def test_exterior_prism_over_footprint(site):
    # A valid exterior point above or below the footprint has finite
    # positive potential and attraction towards the prism.
    v, g, _ = integrate(BOUNDS, site)
    assert v > 0 and g[2] < 0
    point = LocalCoordinates(np.asarray(site) * u.m)
    with np.errstate(invalid="ignore", divide="ignore"):
        actual = PRISM.potential(point).value
        gz = PRISM.differential(point).d_z.value
    # Isolate the historical arctan branch and log(0) defects.
    if site[0] == 20:
        assert np.isnan(actual)
    else:
        assert actual > 10 * v
    assert gz > 0


def test_rotation_in_mixed_units():
    point = CartesianRepresentation([-3, 0] * u.km, [4, 0] * u.km, [8, -9] * u.km)
    field = Centrifugal(omega=1e-4 / u.s)
    # A 5 km distance from the axis gives 0.5*(0.5 m/s)^2.
    np.testing.assert_allclose(
        field.potential(point).to_value(u.m**2 / u.s**2), [0.125, 0], rtol=1e-15
    )
    np.testing.assert_allclose(
        field.differential(point).d_xyz.to_value(u.m / u.s**2),
        [[-3e-5, 0], [4e-5, 0], [0, 0]],
        rtol=1e-15,
    )


def test_permanent_degree_two_potential():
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
