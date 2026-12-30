"""Analytic checks for normal-field subtraction and explicit residual fields."""

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.gravity import GRS80
from thegeodesy.numerics import Harmonics

from pygeoid.models import GravityModel, evaluate_model
from pygeoid.reductions import harmonic_reduction

GM = GRS80.gm
RADIUS = GRS80.a
SITES = ([0, 36, -60] * u.deg, [15, -106, 50] * u.deg, RADIUS)


def field(coefficients, gm=GM, radius=RADIUS):
    return GravityModel(
        name="normal",
        body="Earth",
        tide_system=None,
        coefficients=Harmonics.from_arrays(coefficients),
        gm=gm,
        radius=radius,
    )


def normal_coefficients():
    coefficients = np.zeros((2, 11, 11))
    coefficients[0, 0, 0] = 1
    for n in range(1, 6):
        coefficients[0, 2 * n, 0] = -GRS80.zonal(2 * n) / np.sqrt(4 * n + 1)
    return coefficients


@pytest.mark.parametrize("degree", [0, 1, 2, 3, 9, 10])
def test_matching_normal_field_cancels_through_model_degree(degree):
    model = field(normal_coefficients()).select(max_degree=degree)
    result = harmonic_reduction(model, *SITES, reference=GRS80)

    # Identical coefficients cancel exactly, including the monopole.
    for value in (
        result.disturbing.potential,
        result.spherical_disturbance,
        result.spherical_anomaly,
    ):
        np.testing.assert_array_equal(value.magnitude, np.zeros(3))


def test_small_gravitational_parameter_difference():
    unit = u.m**3 / u.s**2
    delta = np.spacing(GM.m_as(unit)) * unit
    model = field(normal_coefficients(), GM + delta).select(max_degree=0)
    result = harmonic_reduction(model, *SITES, reference=GRS80)
    np.testing.assert_allclose(
        result.disturbing.potential.magnitude, (delta / RADIUS).magnitude, rtol=5e-16
    )


def test_explicit_zero_monopole_and_absent_monopole():
    coefficients = normal_coefficients()
    coefficients[0, 0, 0] = 0
    model = field(coefficients)

    full = harmonic_reduction(model, *SITES, reference=GRS80)
    band = harmonic_reduction(model.select(min_degree=1), *SITES, reference=GRS80)

    # Only the full series subtracts the reference monopole. Allow rounding
    # of GM/r, but require exact cancellation of every retained zonal.
    expected = -GM / RADIUS
    np.testing.assert_allclose(
        full.disturbing.potential.m_as(expected.units), expected.magnitude, rtol=5e-16
    )
    np.testing.assert_array_equal(band.disturbing.potential.magnitude, np.zeros(3))


@pytest.mark.parametrize("first_degree", [0, 10, 11, 12])
def test_normal_subtraction_stops_at_degree_ten(first_degree):
    coefficients = np.zeros((2, 13, 13))
    coefficients[:, :11, :11] = normal_coefficients()
    coefficients[0, 12, 0] = 2.0**-30
    model = field(coefficients).select(min_degree=first_degree)

    result = harmonic_reduction(model, 90 * u.deg, 0 * u.deg, RADIUS, reference=GRS80)

    # At the north pole the surviving fully normalised P12,0 equals sqrt(25).
    # Allow round-off over twelve recurrence steps.
    expected = 5 * coefficients[0, 12, 0] * GM / RADIUS
    np.testing.assert_allclose(
        result.disturbing.potential.m_as(expected.units), expected.magnitude, rtol=5e-15
    )


def test_degree_bands_subtract_reference_and_apply_datum_only_once():
    model = field(normal_coefficients())

    def reduce(band):
        return harmonic_reduction(
            band,
            *SITES,
            reference=GRS80,
            reference_potential=GRS80.surface_potential + 1 * u.m**2 / u.s**2,
        )

    low = reduce(model.select(max_degree=1))
    high = reduce(model.select(min_degree=2))

    assert high.gravity_disturbance is None
    np.testing.assert_array_equal(high.height_anomaly.magnitude, np.zeros(3))
    np.testing.assert_array_equal(
        low.height_anomaly.magnitude, reduce(model).height_anomaly.magnitude
    )
    np.testing.assert_allclose(
        (low.height_anomaly * low.normal).magnitude, -1, rtol=3e-16
    )


def test_explicit_zero_monopole_keeps_degree_two_signal():
    coefficients = np.zeros((2, 3, 3))
    coefficients[0, 2, 0] = 1e-6
    result = evaluate_model(field(coefficients), *SITES).harmonics

    # Fully normalised P20 is -sqrt(5)/2 on the equator.
    expected = -np.sqrt(5) / 2 * 1e-6 * GM / RADIUS
    np.testing.assert_allclose(
        result.field.potential[0].m_as(expected.units), expected.magnitude, rtol=2e-15
    )
    assert coefficients[0, 0, 0] == 0


def test_nonzero_monopole_residual_has_opposite_anomaly_and_disturbance():
    coefficients = normal_coefficients()
    increment = 2.0**-20
    coefficients[0, 0, 0] += increment
    result = harmonic_reduction(field(coefficients), *SITES, reference=GRS80)

    expected = (increment * GM / RADIUS**2).m_as(u.mGal)
    np.testing.assert_allclose(
        result.spherical_disturbance.m_as(u.mGal), expected, rtol=2e-15
    )
    np.testing.assert_allclose(
        result.spherical_anomaly.m_as(u.mGal), -expected, rtol=2e-15
    )


def test_normal_field_rescaled_to_model_constants():
    # Doubling GM and halving the expansion radius scales C00 by 1/2
    # and C20 by 2. The physical field through degree two stays fixed.
    coefficients = normal_coefficients()[:, :3, :3]
    coefficients[0, 0, 0] /= 2
    coefficients[0, 2, 0] *= 2
    model = field(coefficients, 2 * GM, RADIUS.to(u.km) / 2)
    result = harmonic_reduction(model, *SITES, reference=GRS80)

    # Allow a few ulps of the degree-two potential for metre/km conversion.
    np.testing.assert_allclose(
        result.disturbing.potential.magnitude, 0, atol=5e-11, rtol=0
    )


def test_selected_nonrotating_reference_has_analytic_monopole_anomaly():
    from thegeodesy import u as units
    from thegeodesy.geometry import Ellipsoid
    from thegeodesy.gravity import LevelEllipsoid

    surface = Ellipsoid("test", "Earth", 6000 * units.km, 0)
    sphere = LevelEllipsoid(
        surface, 4e14 * units.m**3 / units.s**2, 0 * units.rad / units.s
    )
    coefficients = np.zeros((2, 3, 3))
    coefficients[0, 0, 0] = 1
    model = field(coefficients, 8e14 * u.m**3 / u.s**2, 6000 * u.km)
    radius = [6100, 7100] * u.km
    result = harmonic_reduction(
        model, [0, 45] * u.deg, 17 * u.deg, radius, reference=sphere
    )
    # T=GM/r and gamma=GM/r² for a model with twice the reference GM.
    np.testing.assert_allclose(
        result.height_anomaly.m_as(u.km), radius.magnitude, rtol=3e-15
    )
