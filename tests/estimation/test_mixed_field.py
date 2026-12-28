"""Joint radial gravity and potential controls on a non-rotating sphere."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.fields import FieldSites
from thegeodesy.geometry import Ellipsoid, Position, Site
from thegeodesy.metrology import Quantity
from thegeodesy.referencing import Epoch

from pygeoid.estimation import fit_two_mode_gravity
from pygeoid.models import GravityObservations, GravityRow, PotentialObservations

R = 6371000
K = 1e-8 * R  # m²/s² corresponding to T/R = 1 µGal
V = u.m**2 / u.s**2
EARTH = Ellipsoid("sphere", "Earth", R * u.m, 0)
TIME = Epoch.from_iso("2025-01-01", scale="utc")


def site(key, latitude, radius=R * u.m, frame="F"):
    return Site(
        key,
        Position.from_spherical(
            latitude * u.deg,
            0 * u.deg,
            radius,
            ellipsoid=EARTH,
            frame=frame,
            epoch=TIME,
        ),
    )


def fit(gravity, potential, background=0 * V):
    return fit_two_mode_gravity(
        gravity,
        body="Earth",
        radius=6371 * u.km,
        background=0 * u.uGal,
        potential=potential,
        potential_background=background,
    )


def test_mixed_covariance_and_uncertain_radius():
    # The surface gravity rows are at the equator and pole. A potential
    # at the pole at 2R gives T/R = c/2 + a/24. In µGal after scaling,
    # the same standardised error enters the two observables with
    # opposite signs. Construct a nonzero misfit orthogonal to the design.
    response = np.array([1.0, 0.0, -2.0])
    cov = np.diag([1, 4, 9]) + np.outer(response, response)
    weighted = np.array([-11, -7, 36]) / 36
    expected = cov @ weighted
    y = np.array([-4, 20, 8 / 3]) + expected

    shared = Quantity(0 * u.uGal, uncertainty=1)
    g = Quantity(y[:2] * u.uGal, uncertainty=[1, 2]) + shared * response[:2]
    gravity = GravityObservations(
        FieldSites({"E": site("E", 0), "N": site("N", 90)}),
        ObservationVector(["gE", "gN"], g),
        {f"g{k}": GravityRow("absolute", (k,), (1,), (k,)) for k in "EN"},
        "zero tide",
        "static",
        observable="inward-radial-gravity",
    )
    height = Quantity(0 * u.m, uncertainty=1)
    v = Quantity(y[2:] * K * V, uncertainty=3 * K) - shared * (2 * R * u.m)
    potential = PotentialObservations(
        FieldSites({"P": site("P", 90, height + 2 * R * u.m)}),
        ObservationVector(["v"], v),
        {"v": GravityRow("absolute", ("P",), (1,), ("potential",))},
        "zero-tide",
        "static",
    )

    result = fit(gravity, potential)

    # Small, well-scaled normal equations give an independent gain.
    def gain(dh):
        q = R / (2 * R + dh)
        x = np.array([[1, -0.5], [1, 1], [q, q**3 / 3]])
        wx = np.linalg.solve(cov, x)
        return np.linalg.solve(x.T @ wx, wx.T)

    # At 100 m the centred difference truncation scales as (100/2R)².
    # Allow for cancellation in the differences of O(10) µGal amplitudes.
    derivative = (gain(100) @ y - gain(-100) @ y) / 200
    beta = result.coefficients
    assert_allclose(
        beta.covariance(height).m_as(u.uGal * u.m), derivative, atol=1e-14, rtol=0
    )
    assert_allclose(
        beta.covariance(shared).m_as(u.uGal**2), gain(0) @ response, atol=2e-13, rtol=0
    )
    assert_allclose(
        beta.covariance(beta).m_as(u.uGal**2),
        gain(0) @ cov @ gain(0).T + np.outer(derivative, derivative),
        atol=2e-13,
        rtol=0,
    )

    # Roundoff allowance for the small dense solve, in each output unit.
    assert_allclose(beta.nominal.m_as(u.uGal), [4, 16], atol=2e-12, rtol=0)
    assert_allclose(result.chi_square, weighted @ expected, atol=2e-12, rtol=0)
    assert result.potential is potential
    assert result.residuals.ids == ("gE", "gN")
    assert result.potential_residuals.ids == ("v",)
    assert_allclose(
        result.residuals.values.nominal.m_as(u.uGal), expected[:2], atol=2e-12, rtol=0
    )
    assert_allclose(
        result.potential_residuals.values.nominal.m_as(V),
        K * expected[2:],
        atol=2e-13,
        rtol=0,
    )
    # The misfit is the only residual direction. Its source response
    # is Cw (wᵀs)/(wᵀCw), with the last row converted back to m²/s².
    signed = expected * (weighted @ response) / (weighted @ expected)
    assert_allclose(
        result.potential_residuals.values.covariance(shared).m_as(V * u.uGal),
        K * signed[2:],
        atol=2e-13,
        rtol=0,
    )
    held = result.predict(FieldSites({"target": site("held", 45)}))
    assert_allclose(held.inward.values.nominal.m_as(u.uGal), [8], atol=2e-12, rtol=0)
    assert_allclose(
        held.potential.values.nominal.m_as(V), [K * (4 + 16 / 12)], atol=2e-13, rtol=0
    )


@pytest.fixture
def blocks():
    # A common radius leaves only the quadrupole in both differences.
    # The weighted potential fixes the datum, with an explicit background.
    sites = FieldSites({"E": site("E", 0), "N": site("N", 90)})
    gravity = GravityObservations(
        sites,
        ObservationVector(["g"], Quantity([24] * u.uGal, uncertainty=1)),
        {"g": GravityRow("difference", ("E", "N"), (-1, 1), ("a", "b"))},
        "zero tide",
        "static",
        observable="inward-radial-gravity",
    )
    background = ObservationVector(sites.ids, Quantity.exact([2, 5] * V))
    raw = Quantity([4 / 3 * K + 2, 28 / 3 * K + 5] * V, uncertainty=K)
    reduced = Quantity.stack([raw[1] - raw[0], 0.25 * raw[0] + 0.75 * raw[1]])
    potential = PotentialObservations(
        sites,
        ObservationVector(["dv", "mean"], reduced.to(u.cm**2 / u.s**2)),
        {
            "dv": GravityRow("difference", ("E", "N"), (-1, 1), ("c", "d")),
            "mean": GravityRow.mean({"E": 0.25, "N": 0.75}, parents=("c", "d")),
        },
        "zero tide",
        "static",
    )
    return gravity, potential, background


def test_weighted_potential_supplies_datum_and_keeps_its_sources(blocks):
    gravity, potential, background = blocks
    result = fit(gravity, potential, background)
    reordered = replace(
        potential, observations=potential.observations.take(["mean", "dv"])
    )
    reverse = fit(gravity, reordered, background)

    assert reverse.potential_residuals.ids == ("mean", "dv")
    assert reverse.potential_residuals.values.nominal.units == V
    # Allow roundoff in converting cm²/s², subtracting the background and fitting.
    assert_allclose(
        result.coefficients.nominal.m_as(u.uGal), [4, 16], atol=2e-12, rtol=0
    )
    delta = result.coefficients - reverse.coefficients
    assert_allclose(delta.nominal.m_as(u.uGal), 0, atol=2e-12)
    assert_allclose(delta.uncertainty.std.m_as(u.uGal), 0, atol=2e-12)

    differences = replace(
        potential,
        observations=potential.observations.take(["dv"]),
        rows={"dv": potential.rows["dv"]},
    )
    with pytest.raises(ValueError, match="rank"):
        fit(gravity, differences, background)


def test_incompatible_observations(blocks):
    gravity, potential, background = blocks
    with pytest.raises(ValueError, match="together"):
        fit(gravity, potential, None)
    with pytest.raises(ValueError, match="together"):
        fit(gravity, None, background)
    with pytest.raises(ValueError, match="potential"):
        fit(gravity, gravity, background)
    with pytest.raises(ValueError, match="radial"):
        fit(potential, gravity, background)
    with pytest.raises(ValueError, match="radial"):
        fit(replace(gravity, observable="gravity-magnitude"), potential, background)
    with pytest.raises(ValueError, match="order"):
        fit(gravity, potential, background.take(["N", "E"]))
    with pytest.raises(ValueError, match="Unresolved"):
        fit(gravity, potential, Quantity(0 * V))
    with pytest.raises(ValueError, match="convert"):
        fit(gravity, potential, 1 * u.uGal)
    for options in (dict(tide_system="mean-tide"), dict(correction_basis="other")):
        with pytest.raises(ValueError, match="common"):
            fit(gravity, replace(potential, **options), background)
    other = FieldSites(
        {"E": site("E", 0, frame="other"), "N": site("N", 90, frame="other")}
    )
    with pytest.raises(ValueError, match="frame"):
        fit(gravity, replace(potential, sites=other), background)


def test_potential_requires_unmasked_energies_per_unit_mass(blocks):
    _, potential, _ = blocks
    observations = potential.observations
    with pytest.raises(ValueError, match="active observation"):
        replace(potential, observations=observations.with_mask([True, False]))
    with pytest.raises(ValueError, match="convert"):
        replace(
            potential,
            observations=ObservationVector(
                observations.ids, Quantity([1, 2] * u.uGal, uncertainty=1)
            ),
        )


def test_reused_evidence_and_singular_cross_covariance(blocks):
    gravity, potential, background = blocks
    duplicate = replace(
        gravity,
        observations=ObservationVector(["mean"], gravity.observations.values),
        rows={"mean": gravity.rows["g"]},
    )
    with pytest.raises(ValueError, match="Repeated observation"):
        fit(duplicate, potential, background)
    copied = replace(gravity.rows["g"], parents=("a", "c"))
    with pytest.raises(ValueError, match="Reused parent"):
        fit(replace(gravity, rows={"g": copied}), potential, background)

    # Both blocks separately have positive definite covariance, but the
    # same difference reused under fresh IDs makes the joint one singular.
    same = (potential.observations.values[:1] / (R * u.m)).to(u.uGal)
    gravity = replace(gravity, observations=ObservationVector(["g"], same))
    with pytest.raises(ValueError, match="Singular"):
        fit(gravity, potential, background)
