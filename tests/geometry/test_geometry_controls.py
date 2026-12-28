"""Physical checks for the reference surface, local stations and survey routes."""

import astropy.units as u
import numpy as np
from numpy.testing import assert_allclose

from pygeoid.geometry.coordinates.transform import ecef_to_enu, geodetic_to_cartesian
from pygeoid.geometry.surfaces import Ellipsoid


def test_normal_and_local_axes_at_inclined_station():
    # For the outward unit normal n, the surface point of an ellipsoid
    # x.T A^-1 x = 1 is A n / sqrt(n.T A n). This avoids curvature formulas.
    a = 6378137.0
    b = a * (1 - 1 / 298.257223563)
    ell = Ellipsoid("WGS84")
    origin = np.arctan2(3, 4) * u.rad, np.arctan2(-4, 3) * u.rad, 120 * u.m
    up = np.array([12, -16, 15]) / 25
    east = np.array([4, 3, 0]) / 5
    north = np.cross(up, east)
    normal = np.square([a, a, b]) * up
    station = normal / np.sqrt(normal @ up) + 120 * up

    xyz = geodetic_to_cartesian(*origin, ell)
    assert_allclose([v.to_value(u.m) for v in xyz], station, rtol=0, atol=1e-8)

    # Subtracting two Earth radii loses a few nanometres.
    target = station + 3 * east - 7 * north + 0.25 * up
    local = ecef_to_enu(*(target * u.m), origin, ell)
    assert_allclose([v.to_value(u.m) for v in local], [3, -7, 0.25], rtol=0, atol=1e-8)


def test_equatorial_crossing_in_both_directions():
    # The shortest path crosses 180 degrees. Its length follows from
    # equatorial circumference, independently of the geodesic solver.
    ell = Ellipsoid("WGS84")
    distance = 6378137 * np.pi / 90
    for sign in (1, -1):
        start = 0 * u.deg, sign * 179 * u.deg
        end = 0 * u.deg, -sign * 179 * u.deg
        forward, back, length = ell.inv(*start, *end)
        assert_allclose(length.to_value(u.m), distance, atol=1e-8, rtol=0)
        assert_allclose(
            [forward.to_value(u.deg), back.to_value(u.deg)],
            [sign * 90, -sign * 90],
            atol=1e-12,
            rtol=0,
        )
        lat, lon, reverse = ell.fwd(*start, sign * 90 * u.deg, distance * u.m)
        assert_allclose(
            [lat.to_value(u.deg), lon.to_value(u.deg), reverse.to_value(u.deg)],
            [0, -sign * 179, -sign * 90],
            atol=1e-12,
            rtol=0,
        )


def test_local_radii_from_meridian_ellipse():
    # At the equator the osculating radii are b²/a and a. At the pole
    # the meridian and prime vertical circles both have radius a²/b.
    ell = Ellipsoid("WGS84")
    a, b = 6378137.0, 6356752.314245179
    lat = [0, 90, -90] * u.deg
    for values, expected in (
        (ell.meridian_curvature_radius(lat), [b * b / a, a * a / b, a * a / b]),
        (ell.prime_vertical_curvature_radius(lat), [a, a * a / b, a * a / b]),
    ):
        assert_allclose(values.to_value(u.m), expected, atol=1e-8, rtol=0)
