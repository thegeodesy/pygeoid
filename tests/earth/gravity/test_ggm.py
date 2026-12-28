"""EGM96 functionals against the tabulated ICGEM controls."""

from pathlib import Path

import erfa
import numpy as np
from thegeodesy import u
from thegeodesy.gravity import GRS80

from pygeoid.models import evaluate_model
from pygeoid.reductions import harmonic_reduction

DATA = np.genfromtxt(
    Path(__file__).parent / "data/icgem_test_data.csv", names=True, delimiter=","
)


def spherical(h):
    lon = np.deg2rad(DATA["longitude"])
    x, y, z = erfa.gd2gce(
        6378137.0, GRS80.surface.flattening, lon, np.deg2rad(DATA["latitude"]), h
    ).T
    rho = np.hypot(x, y)
    return np.arctan2(z, rho) * u.rad, lon * u.rad, np.hypot(rho, z) * u.m


def test_degree_selection(egm96):
    assert egm96.select(max_degree=180).coefficients.arrays().shape == (2, 181, 181)


def test_ellipsoid(egm96):
    sites = spherical(0.0)
    gravitation = evaluate_model(egm96, *sites).harmonics
    result = harmonic_reduction(egm96, *sites, reference=GRS80)
    # ICGEM tabulates potential to six decimal places and the acceleration
    # and height functionals to at least seven.
    for actual, unit, column, decimals in [
        (gravitation.field.potential, u.m**2 / u.s**2, "potential_ell", 6),
        (gravitation.field.magnitude, u.mGal, "gravitation", 7),
        (result.total.harmonics.field.magnitude, u.mGal, "gravity_ell", 7),
        (result.spherical_disturbance, u.mGal, "gravity_disturbance_sa", 7),
        (result.spherical_anomaly, u.mGal, "gravity_anomaly_sa", 7),
        (result.height_anomaly, u.m, "height_anomaly_ell", 7),
    ]:
        np.testing.assert_almost_equal(
            actual.m_as(unit), DATA[column], decimals, err_msg=column
        )

    phi, _, r = sites
    np.testing.assert_allclose(
        gravitation.latitude_derivative.m_as(u.m**2 / u.s**2 / u.rad),
        (r * gravitation.field.north).magnitude,
        rtol=2e-15,
    )
    np.testing.assert_allclose(
        gravitation.longitude_derivative.m_as(u.m**2 / u.s**2 / u.rad),
        (r * gravitation.field.east * np.cos(phi)).magnitude,
        rtol=2e-15,
    )
    np.testing.assert_allclose(
        np.linalg.norm(gravitation.cartesian.magnitude, axis=-1),
        gravitation.field.magnitude.magnitude,
        rtol=2e-15,
    )


def test_deflections(egm96):
    result = harmonic_reduction(
        egm96, *spherical(DATA["h_over_geoid"]), reference=GRS80
    )
    # First-order deflections are compared at milliarcsecond resolution.
    for actual, column in [
        (result.east_deflection, "dov_ew"),
        (result.north_deflection, "dov_ns"),
        (result.deflection, "dov_abs"),
    ]:
        np.testing.assert_almost_equal(actual.m_as(u.arcsec), DATA[column], 3)
