"""Exercise the shared normal field at PyGeoid coordinate boundaries."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from thegeodesy import u as units
from thegeodesy.geometry import auxiliary_latitudes, meridian_arc
from thegeodesy.gravity import (
    GRS80,
    clairaut_gravity,
    normal_field,
    normal_gravity,
    surface_gravity,
    vertical_gradient,
    zonal_potential,
)

SURFACE = GRS80.surface
G = units.m / units.s**2
POT = units.m**2 / units.s**2


def test_against_grs80():
    # Moritz, H. (2000). Geodetic Reference System 1980.
    # Journal of Geodesy 74, 128-133. doi:10.1007/s001900050278.
    ell = SURFACE
    # geometric constants
    np.testing.assert_equal(ell.semi_major_axis.m_as(units.m), 6378137.0)
    np.testing.assert_almost_equal(
        ell.semi_minor_axis.m_as(units.m), 6356752.3141, decimal=4
    )
    np.testing.assert_almost_equal(
        ell.linear_eccentricity.m_as(units.m), 521854.0097, decimal=4
    )
    np.testing.assert_almost_equal(
        ell.curvature_radii(90 * units.deg).meridian.m_as(units.m),
        6399593.6259,
        decimal=4,
    )
    np.testing.assert_almost_equal(
        ell.eccentricity_squared, 0.00669438002290, decimal=14
    )
    np.testing.assert_almost_equal(
        ell.second_eccentricity_squared, 0.00673949677548, decimal=14
    )
    np.testing.assert_almost_equal(ell.flattening, 0.00335281068118, decimal=14)
    np.testing.assert_almost_equal(1 / ell.flattening, 298.257222101, decimal=9)
    np.testing.assert_almost_equal(
        meridian_arc(0 * units.deg, 90 * units.deg, ellipsoid=ell).m_as(units.m),
        10001965.7293,
        decimal=4,
    )
    np.testing.assert_almost_equal(
        ell.surface_area.m_as(units.m**2) * 1e-014, 5.10065622, decimal=8
    )
    np.testing.assert_almost_equal(
        ell.volume.m_as(units.m**3) * 1e-021, 1.08320732, decimal=8
    )

    # mean radius
    np.testing.assert_almost_equal(
        ell.mean_radius.m_as(units.m), 6371008.7714, decimal=4
    )
    np.testing.assert_almost_equal(
        ell.authalic_radius.m_as(units.m), 6371007.1810, decimal=4
    )
    np.testing.assert_almost_equal(
        ell.volumetric_radius.m_as(units.m), 6371000.7900, decimal=4
    )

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
    phi = np.linspace(-90, 90, 1801) * units.deg
    angles = auxiliary_latitudes(phi, ellipsoid=SURFACE)
    result = normal_field(angles.reduced, SURFACE.semi_minor_axis)
    # Parametric meridian coordinates (a cos beta, b sin beta).
    beta = angles.reduced.m_as(units.rad)
    radius = np.hypot(
        GRS80.a.m_as(units.m) * np.cos(beta), GRS80.b.m_as(units.m) * np.sin(beta)
    )
    expansion = zonal_potential(angles.geocentric, radius * units.m)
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


def _exterior_field(rho, z):
    # Independent construction on the exterior grids. The semi-major axis
    # of a confocal ellipse is half the sum of distances to the foci.
    e = SURFACE.linear_eccentricity.m_as(units.m)
    major = (np.hypot(rho - e, z) + np.hypot(rho + e, z)) / 2
    axis = np.sqrt((major - e) * (major + e))
    beta = np.arctan2(z / axis, rho / major)
    return normal_field(beta * units.rad, axis * units.m)


def test_potential():
    # Retain the signed Cartesian grid and bound peak memory by processing
    # four planes at a time. Every point lies outside the reference surface.
    r = np.geomspace(SURFACE.semi_minor_axis.m_as(units.m), 1e8, num=100)
    r = np.append(-r[::-1], r)
    for block in np.split(r, 50):
        x, y, z = np.meshgrid(block, r, r, indexing="ij")
        rho = np.hypot(x, y)
        lat = np.arctan2(z, rho)
        radius = np.hypot(rho, z)
        result = _exterior_field(rho, z)

        for centrifugal, expected in [
            (True, result.gravity_potential),
            (False, result.gravitational_potential),
        ]:
            expanded = zonal_potential(
                lat * units.rad,
                radius * units.m,
                centrifugal=centrifugal,
            )
            assert_allclose(expanded.m_as(POT), expected.m_as(POT), rtol=0, atol=5e-5)


def test_height_dependence_uses_geodetic_latitude():
    lat, h = np.meshgrid(np.arange(-90, 90, 0.5), np.arange(1, 1e4, 100))
    phi = np.deg2rad(lat)
    n = SURFACE.curvature_radii(lat * units.deg).prime_vertical.m_as(units.m)
    rho = (n + h) * np.cos(phi)
    z = (n * (1 - SURFACE.eccentricity_squared) + h) * np.sin(phi)
    closed = _exterior_field(rho, z)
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
    from pygeoid.reductions import harmonic_reduction

    with pytest.raises(TypeError, match="LevelEllipsoid"):
        harmonic_reduction(None, 0, 0, 0, reference=SURFACE)
