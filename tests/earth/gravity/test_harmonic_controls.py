"""Independent controls for real harmonics, signed residuals and EGM96."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.gravity import LevelEllipsoid
from thegeodesy.numerics import Harmonics

from pygeoid.models import GravityModel, convert_tide, evaluate_model
from pygeoid.reductions import HarmonicReduction, harmonic_reduction

R = 6_400_000.0
GM = 4.096e14
SPHERE = LevelEllipsoid(
    Ellipsoid("sphere", "Earth", R * u.m, 0),
    GM * u.m**3 / u.s**2,
    0 * u.rad / u.s,
)


def sectoral(tide=None):
    coeff = np.zeros((2, 3, 3))
    coeff[0, 0, 0] = 1
    coeff[:, 2, 2] = 2e-5 * np.array([2, -3]) / np.sqrt(15)
    return GravityModel(
        name="sectoral",
        body="Earth",
        coefficients=Harmonics.from_arrays(coeff),
        gm=SPHERE.gm,
        radius=SPHERE.a,
        tide_system=tide,
    )


def test_sectoral_signed_functionals():
    # T = GM/r (R/r)^2 cos²(phi) (2 cos(2λ) - 3 sin(2λ)) 10^-5
    model = sectoral()
    phi, lam = np.deg2rad([[0, 30, -45, 0], [0, 45, 110, 0]])
    r = R * np.array([1, 1.25, 1.1, 1])
    result = harmonic_reduction(
        model, phi * u.rad, lam * u.rad, r * u.m, reference=SPHERE
    )
    c, s = np.cos(2 * lam), np.sin(2 * lam)
    scale = (R / r) ** 2 * 1e-5
    t = GM / r * scale * np.cos(phi) ** 2 * (2 * c - 3 * s)
    xi = scale * np.sin(2 * phi) * (2 * c - 3 * s)
    eta = 2 * scale * np.cos(phi) * (2 * s + 3 * c)
    g = GM / r**2

    # Conversion to and from the local spherical basis adds rounding.
    for evaluate, unit, expected in (
        (result.disturbing.potential, u.m**2 / u.s**2, t),
        (result.spherical_disturbance, u.m / u.s**2, 3 * t / r),
        (result.spherical_anomaly, u.m / u.s**2, t / r),
        (result.north_deflection, u.rad, xi),
        (result.east_deflection, u.rad, eta),
        (
            result.total.harmonics.field.magnitude,
            u.m / u.s**2,
            np.hypot(g + 3 * t / r, g * np.hypot(xi, eta)),
        ),
    ):
        np.testing.assert_allclose(
            evaluate.m_as(unit), expected, atol=2e-19, rtol=2e-14
        )


def test_off_axis_dipole_and_datum():
    # At r = R a single C11 gives T = A GM/R cos(phi) cos(lambda).
    # At 30 N, 45 W its gradient tilts the upward vertical north and west.
    amplitude = 1e-4
    model = replace(
        sectoral(),
        coefficients=Harmonics([1, 0, amplitude / np.sqrt(3)], [0, 0, 0]),
    )
    datum = SPHERE.surface_potential + 10 * u.m**2 / u.s**2

    def reduce(band):
        return harmonic_reduction(
            band,
            30 * u.deg,
            -45 * u.deg,
            SPHERE.a,
            reference=SPHERE,
            reference_potential=datum,
        )

    full = reduce(model)
    high = reduce(model.select(min_degree=1))

    g = GM / R**2
    height = amplitude * R * np.sqrt(3 / 8)
    radial = 2 * g * height / R
    north = amplitude * np.sqrt(1 / 8)
    east = -amplitude * np.sqrt(1 / 2)
    # Allow rounding in the spherical basis. The two terms in the
    # degree-one anomaly cancel to round-off at the scale of the disturbance.
    for result in (full, high):
        np.testing.assert_allclose(
            result.north_deflection.m_as(u.rad), north, rtol=3e-15
        )
        np.testing.assert_allclose(result.east_deflection.m_as(u.rad), east, rtol=3e-15)
        np.testing.assert_allclose(
            result.spherical_disturbance.magnitude, radial, rtol=3e-15
        )
        np.testing.assert_allclose(
            result.spherical_anomaly.magnitude, 0, atol=3e-15 * radial
        )
    np.testing.assert_allclose(
        full.height_anomaly.m_as(u.m), height - 10 / g, rtol=3e-15
    )
    np.testing.assert_allclose(high.height_anomaly.m_as(u.m), height, rtol=3e-15)
    assert high.gravity_disturbance is None

    # The absolute disturbance includes the horizontal acceleration.
    # Subtraction of normal gravity loses precision on the scale of g.
    magnitude = np.hypot(g + radial, g * np.hypot(north, east))
    np.testing.assert_allclose(
        full.gravity_disturbance.magnitude, magnitude - g, rtol=0, atol=3e-15 * g
    )


def test_derived_quantities_are_independent_of_display_conversions():
    result = harmonic_reduction(
        sectoral(), [15, 40] * u.deg, 20 * u.deg, SPHERE.a, reference=SPHERE
    )
    original = result.height_anomaly.m_as(u.m).copy()
    result.height_anomaly.ito(u.cm)
    assert result.height_anomaly.units == u.m
    np.testing.assert_array_equal(result.height_anomaly.magnitude, original)

    # Direct construction retains the supplied geodetic deflections.
    manual = HarmonicReduction(
        result.total,
        result.reference,
        result.reference_potential,
        result.disturbing,
        result.normal,
        3 * u.arcsec,
        -4 * u.arcsec,
    )
    np.testing.assert_allclose(manual.deflection.m_as(u.arcsec), 5, rtol=1e-15)
    shifted = replace(
        manual, reference_potential=SPHERE.surface_potential + 10 * u.m**2 / u.s**2
    )
    np.testing.assert_allclose(
        shifted.height_anomaly.m_as(u.m), original - 1, rtol=3e-15
    )


@pytest.mark.parametrize("factor", [1 / np.sqrt(5), 1])
def test_permanent_tide_sign_and_scale(factor):
    # A double prime for normalised P20, then the historical amplitude for replay.
    amplitude = -1.9444 * factor * u.m**2 / u.s**2
    with pytest.raises(ValueError):
        convert_tide(sectoral(), "zero-tide", amplitude=amplitude)

    model = sectoral("tide-free")
    converted = convert_tide(model, "zero-tide", amplitude=amplitude)
    assert model.tide_system == "tide-free"
    assert converted.tide_system == "zero-tide"
    site = (90 * u.deg, 0 * u.deg, R * u.m)
    offset = -1.9444 * factor * 0.30190 * (R / 6378137) ** 2 * np.sqrt(5)
    result = harmonic_reduction(converted, *site, reference=SPHERE)
    assert result.disturbing.potential.magnitude == pytest.approx(offset, rel=2e-15)
    restored = convert_tide(converted, "tide-free", amplitude=amplitude)
    np.testing.assert_array_equal(
        restored.coefficients.arrays(), model.coefficients.arrays()
    )


@pytest.mark.parametrize("degree", [0, 2, 72, 360])
def test_egm96_axis_from_zonal_and_order_one_sums(egm96, degree):
    coefficients = egm96.coefficients.arrays()
    gm = egm96.gm.m_as(u.m**3 / u.s**2)
    a = egm96.radius.m_as(u.m)
    model = egm96.select(max_degree=degree)
    sign = np.array([[1], [-1]])
    r = np.array([[a], [a + 250_000]])
    result = evaluate_model(
        model, [90, -90] * u.deg, [29, 245] * u.deg, r.ravel() * u.m
    ).harmonics
    n = np.arange(degree + 1)
    # P_n(±1)=(±1)^n, P'_n(±1)=(±1)^(n+1) n(n+1)/2.
    zonal = gm / r * (sign * a / r) ** n * np.sqrt(2 * n + 1)
    v = zonal * coefficients[0, : degree + 1, 0]
    xy = sign * zonal / r * np.sqrt(n * (n + 1) / 2)
    expected = np.vstack(
        [
            (xy @ coefficients[:, : degree + 1, 1].T).T,
            (-sign / r * ((n + 1) * v).sum(axis=1, keepdims=True)).ravel(),
        ]
    )
    # Allow for rounding in the recurrence while resolving the much
    # smaller horizontal components (absolute tolerance 0.0002 microgal).
    np.testing.assert_allclose(
        result.cartesian.T.m_as(u.m / u.s**2), expected, atol=2e-12, rtol=0
    )
    np.testing.assert_allclose(
        result.field.potential.magnitude, v.sum(axis=1), atol=2e-7, rtol=0
    )


def test_egm96_at_survey_rows(egm96):
    from thegeodesy.data import ObservationVector
    from thegeodesy.fields import FieldSites
    from thegeodesy.geometry import paired_sites
    from thegeodesy.gravity import GRS80
    from thegeodesy.metrology import Quantity
    from thegeodesy.referencing import Epoch

    from pygeoid.models import (
        GravityObservations,
        GravityRow,
        compare_gravity,
    )

    table = np.genfromtxt(
        Path(__file__).parent / "data/icgem_test_data.csv", names=True, delimiter=","
    )[:3]
    # Synthetic epoch and frame label for a static ICGEM calculation.
    points = paired_sites(
        ["a", "b", "c"],
        table["latitude"] * u.deg,
        table["longitude"] * u.deg,
        np.zeros(3) * u.m,
        ellipsoid=GRS80.surface,
        frame="control",
        epoch=Epoch(2451545, scale="tt"),
    )
    sites = FieldSites(dict(zip(("A", "B", "C"), points, strict=True)))
    rows = {
        "station": GravityRow("absolute", ("B",), (1,), ("b",)),
        "tie": GravityRow("difference", ("C", "A"), (-1, 1), ("c", "a")),
        "mean": GravityRow("mean", ("A", "B", "C"), (0.25, 0.25, 0.5), ("a", "b", "c")),
    }
    a, b, c = table["gravity_ell"]
    values = Quantity.exact([b, a - c, (a + b + 2 * c) / 4] * u.mGal)
    data = GravityObservations(
        sites,
        ObservationVector(tuple(rows), values),
        rows,
        "tide-free",
        "ICGEM",
        observable="gravity-magnitude",
    )
    result = compare_gravity(
        data,
        replace(egm96, frame="control"),
        omega=GRS80.omega,
        correction_basis="ICGEM",
    )

    # Two endpoints can each round by half a unit in the last tabulated
    # mGal digit, with further binary64 rounding in the synthesis.
    np.testing.assert_allclose(
        result.residuals.values.nominal.m_as(u.uGal), 0, atol=2e-5, rtol=0
    )
