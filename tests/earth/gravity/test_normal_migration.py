"""Numerical controls for separating the normal and observed fields."""

import numpy as np
from numpy.testing import assert_allclose
from thegeodesy import u as units
from thegeodesy.geometry import Position
from thegeodesy.gravity import GRS80, normal_field, normal_gravity
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch

from pygeoid.models import GravityModel
from pygeoid.reductions import harmonic_reduction


def test_grs80_level_surface_and_zonals():
    ell = GRS80
    # Independent 65-digit solution of the defining J2 equation. The
    # binary64 difference of arctangent terms loses several digits.
    assert_allclose(ell.b.m_as(units.m), 6356752.314140348, rtol=0, atol=2e-7)
    assert_allclose(
        ell.surface_potential.m_as(units.m**2 / units.s**2),
        62636860.85004612,
        rtol=0,
        atol=1e-6,
    )
    zonals = [ell.zonal(2 * i) for i in range(1, 5)]
    assert_allclose(
        zonals,
        [
            0.00108263,
            -2.3709122186495067e-6,
            6.083470628388194e-9,
            -1.4268140597127648e-11,
        ],
        rtol=5e-11,
        atol=0,
    )


def test_confocal_field_against_independent_normal_zonals():
    # GRS80 (Moritz, 2000, doi:10.1007/s001900050278).
    # Evaluate GM/r [1 - sum J_n (a/r)^n P_n(z/r)] + omega^2 x^2/2
    # at longitude zero with 65 decimal digits through degree 40.
    # Differentiate in Cartesian x,z and take the gradient norm.
    ell = GRS80
    phi = [38, -57, 45] * units.deg
    h = [6, 2, -0.25] * units.km
    coordinates = [
        Position.from_geodetic(
            lat,
            0 * units.deg,
            height,
            ellipsoid=ell.surface,
            frame="F",
            epoch=Epoch(2451545, scale="tt"),
        ).confocal
        for lat, height in zip(phi, h, strict=True)
    ]
    beta = np.array([p.latitude.nominal.m_as(units.rad) for p in coordinates])
    axis = np.array([p.axis.nominal.m_as(units.m) for p in coordinates])
    point = normal_field(beta * units.rad, axis * units.m, field=ell)
    g = point.gravity.m_as(units.m / units.s**2)
    potential = point.gravity_potential.m_as(units.m**2 / units.s**2)
    series = normal_gravity(
        phi,
        ellipsoidal_height=h,
        law="equator",
    )

    assert_allclose(
        g, [9.781438915074778, 9.810588737080696, 9.806970647422348], atol=6e-12, rtol=0
    )
    assert_allclose(
        potential,
        [62578116.770549655, 62617233.50703594, 62639312.49627547],
        atol=1e-5,
        rtol=0,
    )
    # This historical expansion uses equatorial gravity in both height terms.
    assert_allclose(
        series.m_as(units.m / units.s**2),
        [9.781439429554514, 9.810588928518852, 9.806970620656882],
        atol=6e-12,
        rtol=0,
    )


def test_gravity_model_against_a_prescribed_zonal_difference():
    # The model deviates by delta J2 from the defining GRS80 constant.
    # For degree two the radial disturbance is 3*T/r and the anomaly T/r.
    ell = GRS80
    a, gm = 6378137.0, 3986005e8
    change = 2.0**-22
    coeffs = np.zeros((2, 3, 3))
    coeffs[0, 0, 0] = 1
    coeffs[0, 2, 0] = -(0.00108263 + change) / np.sqrt(5)
    model = GravityModel(
        name="zonal",
        body="Earth",
        tide_system=None,
        coefficients=Harmonics.from_arrays(coeffs),
        gm=gm * units.m**3 / units.s**2,
        radius=a * units.m,
    )
    lat = np.array([0.0, -60.0, 30.0, -60.0])
    r = a + np.array([0.0, 800.0, 5000.0, 800.0])
    result = harmonic_reduction(
        model,
        lat * units.deg,
        [12, 15, -90, 15] * units.deg,
        r * units.m,
        reference=ell,
    )

    p = (3 * np.sin(np.deg2rad(lat)) ** 2 - 1) / 2
    t = -gm / r * (a / r) ** 2 * change * p
    # Subtracting two degree-two terms close to 1e-3 to obtain 2e-7.
    assert_allclose(
        result.disturbing.potential.m_as(units.m**2 / units.s**2),
        t,
        rtol=5e-12,
        atol=0,
    )
    assert_allclose(
        result.spherical_disturbance.m_as(units.mGal),
        3e5 * t / r,
        rtol=5e-12,
        atol=0,
    )
    assert_allclose(
        result.spherical_anomaly.m_as(units.mGal),
        1e5 * t / r,
        rtol=5e-12,
        atol=0,
    )
