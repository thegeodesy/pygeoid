"""Exercise the shared normal field at PyGeoid coordinate boundaries."""

import astropy.units as u
import numpy as np
import pytest
from numpy.testing import assert_allclose
from thegeodesy import u as units
from thegeodesy.gravity import (
    GRS80,
    clairaut_gravity,
    normal_field,
    normal_gravity,
    surface_gravity,
    vertical_gradient,
    zonal_potential,
)

from pygeoid.geometry.coordinates import transform
from pygeoid.geometry.surfaces import Ellipsoid

SURFACE = Ellipsoid(a=GRS80.a.m_as(units.m) * u.m, f=GRS80.surface.flattening * u.one)
G = units.m / units.s**2
POT = units.m**2 / units.s**2


def test_against_grs80():
    # Moritz, H. (2000). Geodetic Reference System 1980.
    # Journal of Geodesy 74, 128-133. doi:10.1007/s001900050278.
    ell = SURFACE
    # geometric constants
    np.testing.assert_equal(ell.a.value, 6378137.0)
    np.testing.assert_almost_equal(ell.b.value, 6356752.3141, decimal=4)
    np.testing.assert_almost_equal(
        ell.linear_eccentricity.value, 521854.0097, decimal=4
    )
    np.testing.assert_almost_equal(
        ell.polar_curvature_radius.value, 6399593.6259, decimal=4
    )
    np.testing.assert_almost_equal(
        ell.eccentricity_squared.value, 0.00669438002290, decimal=14
    )
    np.testing.assert_almost_equal(
        ell.second_eccentricity_squared.value, 0.00673949677548, decimal=14
    )
    np.testing.assert_almost_equal(ell.flattening.value, 0.00335281068118, decimal=14)
    np.testing.assert_almost_equal(
        ell.reciprocal_flattening.value, 298.257222101, decimal=9
    )
    np.testing.assert_almost_equal(
        ell.quadrant_distance.value, 10001965.7293, decimal=4
    )
    np.testing.assert_almost_equal(
        ell.surface_area.value * 1e-014, 5.10065622, decimal=8
    )
    np.testing.assert_almost_equal(ell.volume.value * 1e-021, 1.08320732, decimal=8)

    # mean radius
    kind = "arithmetic"
    np.testing.assert_almost_equal(ell.mean_radius(kind).value, 6371008.7714, decimal=4)
    kind = "same_area"
    np.testing.assert_almost_equal(ell.mean_radius(kind).value, 6371007.1810, decimal=4)
    kind = "same_volume"
    np.testing.assert_almost_equal(ell.mean_radius(kind).value, 6371000.7900, decimal=4)

    np.testing.assert_almost_equal(
        GRS80.surface_potential.m_as(POT), 62636860.850, decimal=3
    )
    np.testing.assert_almost_equal(
        GRS80.equatorial_gravity.m_as(G), 9.7803267715, decimal=10
    )
    np.testing.assert_almost_equal(
        GRS80.polar_gravity.m_as(G), 9.8321863685, decimal=10
    )
    np.testing.assert_almost_equal(GRS80.gravity_flattening, 0.005302440112, decimal=12)
    np.testing.assert_almost_equal(
        GRS80.somigliana_constant, 0.001931851353, decimal=12
    )
    np.testing.assert_almost_equal(GRS80.m, 0.00344978600308, decimal=14)
    np.testing.assert_almost_equal(GRS80.zonal(4), -0.00000237091222, decimal=14)
    np.testing.assert_almost_equal(GRS80.zonal(6), 0.00000000608347, decimal=14)
    np.testing.assert_almost_equal(GRS80.zonal(8), -0.00000000001427, decimal=14)
    np.testing.assert_almost_equal(GRS80.mean_gravity.m_as(G), 9.797644656, decimal=9)
    np.testing.assert_almost_equal(
        surface_gravity(45 * units.deg).m_as(G), 9.806199203, decimal=9
    )


def test_surface_gravity_and_potential():
    lat = np.linspace(-90, 90, 1801) * u.deg
    phi = lat.to_value(u.rad) * units.rad
    beta, _, axis = transform.geodetic_to_ellipsoidal(
        lat=lat, lon=0 * u.deg, height=0 * u.m, ell=SURFACE
    )
    geocentric, _, radius = transform.geodetic_to_spherical(
        lat=lat, lon=0 * u.deg, height=0 * u.m, ell=SURFACE
    )

    result = normal_field(
        beta.to_value(u.rad) * units.rad, axis.to_value(u.m) * units.m
    )
    expansion = zonal_potential(
        geocentric.to_value(u.rad) * units.rad, radius.to_value(u.m) * units.m
    )
    exact = surface_gravity(phi)
    approx = clairaut_gravity(phi, model=GRS80)

    assert_allclose(
        result.gravity_potential.m_as(POT),
        GRS80.surface_potential.m_as(POT),
        rtol=0,
        atol=1.0e-7,
    )
    assert_allclose(
        expansion.m_as(POT), result.gravity_potential.m_as(POT), rtol=0, atol=2.0e-6
    )
    assert_allclose(result.gravity.m_as(G), exact.m_as(G), rtol=0, atol=4.0e-14)
    assert_allclose(exact.m_as(G), approx.m_as(G), rtol=0, atol=5e-7)
    assert_allclose(
        approx.m_as(units.mGal),
        clairaut_gravity(phi, model="1980").m_as(units.mGal),
        rtol=0,
        atol=0.1,
    )
    assert_allclose(
        vertical_gradient(phi).m_as(units.s**-2), -0.3086e-5, rtol=0, atol=5e-9
    )


def test_potential():
    # Retain the signed Cartesian grid and bound peak memory by processing
    # four planes at a time. Every point lies outside the reference surface.
    r = np.geomspace(SURFACE.b.value, 1e8, num=100)
    r = np.append(-r[::-1], r)
    for block in np.split(r, 50):
        x, y, z = np.meshgrid(block, r, r, indexing="ij") * u.m
        lat, _, radius = transform.cartesian_to_spherical(x, y, z)
        beta, _, axis = transform.cartesian_to_ellipsoidal(x, y, z, ell=SURFACE)
        result = normal_field(
            beta.to_value(u.rad) * units.rad, axis.to_value(u.m) * units.m
        )

        for centrifugal, expected in [
            (True, result.gravity_potential),
            (False, result.gravitational_potential),
        ]:
            expanded = zonal_potential(
                lat.to_value(u.rad) * units.rad,
                radius.to_value(u.m) * units.m,
                centrifugal=centrifugal,
            )
            assert_allclose(expanded.m_as(POT), expected.m_as(POT), rtol=0, atol=5e-5)


def test_height_dependence_uses_geodetic_latitude():
    lat, h = np.meshgrid(np.arange(-90, 90, 0.5), np.arange(1, 1e4, 100))
    beta, _, axis = transform.geodetic_to_ellipsoidal(
        lat=lat * u.deg, lon=0 * u.deg, height=h * u.m, ell=SURFACE
    )
    closed = normal_field(
        beta.to_value(u.rad) * units.rad, axis.to_value(u.m) * units.m
    )
    approx = normal_gravity(
        lat * units.deg, ellipsoidal_height=h * units.m, law="equator"
    )

    assert_allclose(approx.m_as(G), closed.gravity.m_as(G), atol=1.5e-6, rtol=0)
    assert_allclose(
        normal_gravity(lat * units.deg, ellipsoidal_height=h * units.m).m_as(G),
        closed.gravity.m_as(G),
        atol=4.0e-14,
        rtol=0,
    )


def test_pure_shape_is_not_a_normal_field():
    from pygeoid.earth.gravity.ggm import GlobalGravityFieldModel

    with pytest.raises(TypeError, match="LevelEllipsoid"):
        GlobalGravityFieldModel(
            np.zeros((2, 3, 3)) * u.one,
            3986005e8 * u.m**3 / u.s**2,
            6378137 * u.m,
            ell=SURFACE,
        )
