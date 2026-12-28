"""Analytic checks for normal-field subtraction and explicit residual fields."""

import astropy.units as u
import numpy as np
import pytest

pytest.importorskip("pyshtools")

from pygeoid.earth.gravity.ggm import GlobalGravityFieldModel, SHGravPotential
from pygeoid.earth.gravity.normal import LevelEllipsoid
from pygeoid.geometry import Position

ELL = LevelEllipsoid("GRS80")
SITES = Position.from_spherical([0, 36, -60], [15, -106, 50], ELL.a, ell=ELL)


def normal_coefficients():
    coefficients = np.zeros((2, 11, 11)) * u.one
    coefficients[0, 0, 0] = 1
    for n in range(1, 6):
        coefficients[0, 2 * n, 0] = -ELL.j2n(n) / np.sqrt(4 * n + 1)
    return coefficients


@pytest.mark.parametrize("degree", [0, 1, 2, 3, 9, 10])
def test_matching_normal_field_cancels_through_model_degree(degree):
    model = GlobalGravityFieldModel(
        normal_coefficients(), ELL.gm, ELL.a, lmax=degree, ell=ELL
    )

    # Identical coefficients cancel exactly, including the monopole.
    for evaluate in (
        model.anomalous_potential,
        model.gravity_disturbance_sa,
        model.gravity_anomaly_sa,
    ):
        np.testing.assert_array_equal(evaluate(SITES).value, np.zeros(3))


def test_explicit_zero_monopole_keeps_degree_two_signal():
    coefficients = np.zeros((2, 3, 3)) * u.one
    coefficients[0, 2, 0] = 1e-6
    potential = SHGravPotential(coefficients, ELL.gm, ELL.a)
    model = GlobalGravityFieldModel(coefficients, ELL.gm, ELL.a, ell=ELL)

    # Fully normalised P20 is -sqrt(5)/2 on the equator.
    expected = -np.sqrt(5) / 2 * 1e-6 * ELL.gm / ELL.a
    for evaluate in (potential.potential, model.gravitational_potential):
        np.testing.assert_allclose(
            evaluate(SITES)[0].to_value(expected.unit), expected.value, rtol=2e-15
        )
    assert coefficients[0, 0, 0] == 0


def test_nonzero_monopole_residual_has_opposite_anomaly_and_disturbance():
    coefficients = normal_coefficients()
    increment = 2.0**-20
    coefficients[0, 0, 0] += increment
    model = GlobalGravityFieldModel(coefficients, ELL.gm, ELL.a, ell=ELL)

    expected = (increment * ELL.gm / ELL.a**2).to_value(u.mGal)
    np.testing.assert_allclose(
        model.gravity_disturbance_sa(SITES).value, expected, rtol=2e-15
    )
    np.testing.assert_allclose(
        model.gravity_anomaly_sa(SITES).value, -expected, rtol=2e-15
    )


def test_normal_field_rescaled_to_model_constants():
    # Doubling GM and halving the expansion radius scales C00 by 1/2
    # and C20 by 2. The physical field through degree two stays fixed.
    coefficients = normal_coefficients()[:, :3, :3]
    coefficients[0, 0, 0] /= 2
    coefficients[0, 2, 0] *= 2
    model = GlobalGravityFieldModel(
        coefficients, 2 * ELL.gm, ELL.a.to(u.km) / 2, ell=ELL
    )

    # Allow a few ulps of the degree-two potential for metre/km conversion.
    np.testing.assert_allclose(
        model.anomalous_potential(SITES).value, 0, atol=5e-11, rtol=0
    )
