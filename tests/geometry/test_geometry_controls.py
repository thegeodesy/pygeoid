"""Physical checks for the reference surface, local stations and survey routes."""

from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
from thegeodesy import u
from thegeodesy.geometry import (
    LocalFrame,
    Position,
    direct_geodesic,
    inverse_geodesic,
    meridian_arc,
)
from thegeodesy.gravity import GRS80, WGS84
from thegeodesy.referencing import Epoch


def test_normal_and_local_axes_at_inclined_station():
    # For the outward unit normal n, the surface point of an ellipsoid
    # x.T A^-1 x = 1 is A n / sqrt(n.T A n). This avoids curvature formulas.
    a = 6378137.0
    b = a * (1 - 1 / 298.257223563)
    ell = WGS84.surface
    origin = np.arctan2(3, 4) * u.rad, np.arctan2(-4, 3) * u.rad, 120 * u.m
    up = np.array([12, -16, 15]) / 25
    east = np.array([4, 3, 0]) / 5
    north = np.cross(up, east)
    normal = np.square([a, a, b]) * up
    station = normal / np.sqrt(normal @ up) + 120 * up

    point = Position.from_geodetic(
        *origin, ellipsoid=ell, frame="F", epoch=Epoch(2451545, scale="tt")
    )
    assert_allclose(point.xyz.nominal.m_as(u.m), station, rtol=0, atol=1e-8)

    # Subtracting two Earth radii loses a few nanometres.
    target = station + 3 * east - 7 * north + 0.25 * up
    local = LocalFrame(point).offset(
        Position(target * u.m, ell, point.frame, point.epoch)
    )
    assert_allclose(local.nominal.m_as(u.m), [3, -7, 0.25], rtol=0, atol=1e-8)


def test_equatorial_crossing_in_both_directions():
    # The shortest path crosses 180 degrees. Its length follows from
    # equatorial circumference, independently of the geodesic solver.
    ell = WGS84.surface
    distance = 6378137 * np.pi / 90
    for sign in (1, -1):
        start = 0 * u.deg, sign * 179 * u.deg
        end = 0 * u.deg, -sign * 179 * u.deg
        length, forward, back = inverse_geodesic(*start, *end, ellipsoid=ell)
        assert_allclose(length.m_as(u.m), distance, atol=1e-8, rtol=0)
        assert_allclose(
            [forward.m_as(u.deg), back.m_as(u.deg)],
            [sign * 90, -sign * 90],
            atol=1e-12,
            rtol=0,
        )
        lat, lon, reverse = direct_geodesic(
            *start, sign * 90 * u.deg, distance * u.m, ellipsoid=ell
        )
        assert_allclose(
            [lat.m_as(u.deg), lon.m_as(u.deg), reverse.m_as(u.deg)],
            [0, -sign * 179, -sign * 90],
            atol=1e-12,
            rtol=0,
        )


def test_local_radii_from_meridian_ellipse():
    # At the equator the osculating radii are b²/a and a. At the pole
    # the meridian and prime vertical circles both have radius a²/b.
    ell = WGS84.surface
    a, b = 6378137.0, 6356752.314245179
    lat = [0, 90, -90] * u.deg
    for values, expected in (
        (ell.curvature_radii(lat).meridian, [b * b / a, a * a / b, a * a / b]),
        (ell.curvature_radii(lat).prime_vertical, [a, a * a / b, a * a / b]),
    ):
        assert_allclose(values.m_as(u.m), expected, atol=1e-8, rtol=0)


def test_southern_meridian_and_curvature():
    # Deakin and Hunter (2010), Geometric Geodesy Part A, pp. 87–88.
    # The published distances are rounded to millimetres. The meridian
    # integral is signed northwards, so the southern arc is negative.
    ell = GRS80.surface
    lat = -(37 + 48 / 60 + 33.1234 / 3600) * u.deg
    radii = ell.curvature_radii(lat)
    # The tabulated radius sqrt(M N) is the inverse square root of
    # Gaussian curvature, distinct from the reciprocal mean curvature.
    assert_allclose(radii.meridian.m_as(u.m), 6359422.962, rtol=0, atol=0.001)
    assert_allclose(radii.prime_vertical.m_as(u.m), 6386175.289, rtol=0, atol=0.001)
    assert_allclose(
        1 / np.sqrt(radii.gaussian_curvature.m_as(u.m**-2)),
        6372785.088,
        rtol=0,
        atol=0.001,
    )
    m, n = 6359422.962, 6386175.289
    assert_allclose(
        1 / radii.mean_curvature.m_as(u.m**-1), 2 * m * n / (m + n), rtol=0, atol=0.001
    )
    arc = meridian_arc(0 * u.deg, lat, ellipsoid=ell)
    assert_allclose(arc.m_as(u.m), -4186320.340, rtol=0, atol=0.001)


def test_geographiclib_controls():
    # Karney's GeodTest short data, distributed with this test suite.
    # https://geographiclib.sourceforge.io/html/geodesic.html#testgeod
    path = Path(__file__).parent / "data" / "GeodTest-short.dat.gz"
    a, b, az, c, d, arrival, distance, _, reduced, _ = np.loadtxt(path, unpack=True)
    assert len(a) == 10000
    ell = WGS84.surface
    direct = direct_geodesic(
        a * u.deg, b * u.deg, az * u.deg, distance * u.m, ellipsoid=ell
    )
    inverse = inverse_geodesic(
        a * u.deg, b * u.deg, c * u.deg, d * u.deg, ellipsoid=ell
    )

    def angle(actual, expected, tolerance):
        difference = (actual.m_as(u.deg) - expected + 180) % 360 - 180
        assert_allclose(difference, 0, rtol=0, atol=tolerance)
        return np.deg2rad(difference)

    # The file supplies the forward arrival bearing. Near a pole the
    # angular error in longitude and bearing is amplified by sec(latitude).
    angle(direct.latitude, c, 1e-12)
    angle(direct.longitude, d, 1e-8)
    angle(direct.back_azimuth, arrival - 180, 1e-8)
    # Allow a few ulps of an Earth circumference. Inverse bearings near
    # multiple shortest paths are ill-conditioned for rounded endpoints.
    assert_allclose(inverse.distance.m_as(u.m), distance, rtol=0, atol=1e-8)
    # Karney (2013), section 3. The transverse displacement to first
    # order is m12 times the azimuth error in radians. At row 9074
    # m12 is only 0.136 mm, so 0.0005 degrees represents about 1 nm.
    # Keep a separate angular bound even where m12 vanishes.
    for bearings, expected in (
        (inverse.azimuth, az),
        (inverse.back_azimuth, arrival - 180),
    ):
        delta = angle(bearings, expected, 1e-3)
        assert_allclose(reduced * delta, 0, rtol=0, atol=2e-8)
    regular = (distance > 1e4) & (distance < 1.9e7) & (abs(a) < 85) & (abs(c) < 85)
    assert regular.any()
    angle(inverse.azimuth[regular], az[regular], 1e-9)
    angle(inverse.back_azimuth[regular], arrival[regular] - 180, 1e-9)
