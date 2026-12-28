"""Polar derivatives against Cartesian degree-one and zonal fields."""

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics, associated_legendre

from pygeoid.models import GravityModel, evaluate_model
from pygeoid.reductions import harmonic_reduction


def model(coeff):
    return GravityModel(
        name="polar",
        body="Earth",
        tide_system=None,
        coefficients=Harmonics.from_arrays(coeff),
        gm=GM,
        radius=R,
    )


R = 6_400_000 * u.m
GM = 10 * u.m / u.s**2 * R**2
ACCEL = u.m / u.s**2
POTENTIAL = u.m**2 / u.s**2


@pytest.mark.parametrize("sign", [-1, 1])
def test_dipole_limits_across_meridians(sign):
    # V = GM*a*(2x - y)/r³. In particular dV/dlambda vanishes at a pole
    # but the horizontal Cartesian gradient there is GM*a*(2,-1)/r³.
    coeff = np.zeros((2, 3, 3))
    coeff[:, 1, 1] = np.array([2, -1]) / np.sqrt(3)
    field = model(coeff)
    lat = sign * np.array([89.7, 89.8, 89.99999999, 90, 90, 90])
    lon = np.array([30, 45, 75, 0, 90, 160])
    radius = R * np.array([1, 1, 1.1, 1, 1, 1])
    result = evaluate_model(field, lat * u.deg, lon * u.deg, radius).harmonics

    phi, lam = np.deg2rad(lat), np.deg2rad(lon)
    c = np.where(abs(lat) == 90, 0, np.cos(phi))
    s = np.sin(phi)
    f = (GM * R / radius**2).m_as(POTENTIAL)
    horizontal = 2 * np.cos(lam) - np.sin(lam)
    expected_lat = -f * s * horizontal
    expected_lon = -f * c * (2 * np.sin(lam) + np.cos(lam))
    direction = np.array([c * np.cos(lam), c * np.sin(lam), s])
    expected = (f / radius.magnitude) * (
        np.array([[2], [-1], [0]]) - 3 * c * horizontal * direction
    )

    # A few dozen binary64 rounding steps for normalisation and rotation.
    np.testing.assert_allclose(
        result.cartesian.T.m_as(ACCEL), expected, atol=2e-13, rtol=0
    )
    np.testing.assert_allclose(
        result.latitude_derivative.m_as(POTENTIAL / u.rad), expected_lat, rtol=1e-14
    )
    np.testing.assert_allclose(
        result.longitude_derivative.m_as(POTENTIAL / u.rad), expected_lon, rtol=1e-14
    )


@pytest.mark.parametrize("lat", [-90, -89.8, 89.8, 90])
def test_zonal_latitude_limit(lat):
    coeff = np.zeros((2, 3, 3))
    coeff[0, 2, 0] = 1 / np.sqrt(5)
    field = model(coeff)
    result = evaluate_model(field, lat * u.deg, 42 * u.deg, R).harmonics
    # d P2(sin phi)/d phi = 3 sin phi cos phi.
    phi = np.deg2rad(lat)
    expected = 0 if abs(lat) == 90 else 3 * np.sin(phi) * np.cos(phi)
    value = result.latitude_derivative * u.rad / (GM / R)
    np.testing.assert_allclose(
        value.m_as(u.dimensionless), expected, atol=3e-16, rtol=0
    )


@pytest.mark.parametrize("sign", [-1, 1])
def test_polar_deflection_uses_the_supplied_meridian(sign):
    from thegeodesy import u as units
    from thegeodesy.geometry import Ellipsoid
    from thegeodesy.gravity import LevelEllipsoid

    sphere = LevelEllipsoid(
        Ellipsoid("sphere", "Earth", 6400 * units.km, 0),
        4.096e14 * units.m**3 / units.s**2,
        0 * units.rad / units.s,
    )
    coeff = np.zeros((2, 3, 3))
    coeff[0, 0, 0] = 1
    coeff[1, 1, 1] = 1e-5 / np.sqrt(3)
    field = model(coeff)
    lon = np.array([0, 45, 90, 165])
    result = harmonic_reduction(
        field, sign * 90 * u.deg, lon * u.deg, R, reference=sphere
    )

    # A fixed +y anomaly gives -cos(lambda) east deflection and
    # +/-sin(lambda) north deflection. Their norm is constant.
    for method, expected in [
        (result.deflection, np.ones(4)),
        (result.north_deflection, sign * np.sin(np.deg2rad(lon))),
        (result.east_deflection, -np.cos(np.deg2rad(lon))),
    ]:
        np.testing.assert_allclose(
            method.m_as(u.rad), 1e-5 * expected, rtol=0, atol=2e-19
        )


@pytest.mark.parametrize("latitude", [-90, -87.14, 87.13, 89.99999999, 90])
def test_degree_360_addition_theorem(latitude):
    n = 360
    p, north, east = associated_legendre(n, np.deg2rad(latitude))
    # The addition theorem gives constant power at every latitude.
    # The two directional derivatives split n(n+1) times that power equally.
    power = 2 * n + 1
    directional = n * (n + 1) * power / 2
    actual = [row[-n - 1 :] @ row[-n - 1 :] for row in (p, north, east)]
    # Allow accumulated rounding in the degree recurrence at the switch.
    np.testing.assert_allclose(actual, [power, directional, directional], rtol=2e-11)
