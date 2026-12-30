"""Controlled disturbances in a two-mode field and separate validation sites."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.optimize import root
from thegeodesy import u
from thegeodesy.analysis import RankError
from thegeodesy.data import ObservationVector
from thegeodesy.fields import FieldSites
from thegeodesy.geometry import Ellipsoid, Position, Site
from thegeodesy.metrology import Quantity, Source
from thegeodesy.referencing import Epoch

from pygeoid.estimation import fit_two_mode_gravity
from pygeoid.models import GravityObservations, GravityRow, PotentialObservations

R = 6_371_000
K = 1e-8 * R  # m²/s² per µGal of T/R
V = u.m**2 / u.s**2
EARTH = Ellipsoid("sphere", "Earth", R * u.m, 0)
TIME = Epoch.from_iso("2025-01-01", scale="utc")


def site(key, latitude, radius=R * u.m):
    position = Position.from_spherical(
        latitude * u.deg, 0 * u.deg, radius, ellipsoid=EARTH, frame="F", epoch=TIME
    )
    return Site(key, position)


def block(points, values, *, potential=False):
    sites = FieldSites(points)
    rows = {k: GravityRow("absolute", (k,), (1,), (f"raw-{k}",)) for k in points}
    args = sites, ObservationVector(sites.ids, values), rows, "zero tide", "static"
    if potential:
        return PotentialObservations(*args)
    return GravityObservations(*args, observable="inward-radial-gravity")


def fit(gravity, background=0 * u.uGal, **kwargs):
    return fit_two_mode_gravity(
        gravity, body="Earth", radius=R * u.m, background=background, **kwargs
    )


@pytest.mark.parametrize("disturbance", [0, 10, 100])
def test_disturbed_equatorial_visit_and_independent_midlatitude(disturbance):
    # Surface field g = 4 + 16 P₂(sin φ). Three visits to the equator
    # and one polar reading determine the field at a separate 45° mark.
    zero = Quantity(0 * u.uGal, uncertainty=3)
    readings = Quantity([-4, -4, -4 + disturbance, 20] * u.uGal, uncertainty=1)
    points = {k: site("equator", 0) for k in "ABC"}
    training = block({**points, "N": site("pole", 90)}, readings + zero)
    check = block(
        {"M": site("mid", 45)}, Quantity([8] * u.uGal, uncertainty=0.5) + zero
    )
    groups = {k: k for k in "NCBA"}

    quadratic = fit(training)
    robust = fit(
        training, huber_groups=groups, cutoff=1, shared_sources=tuple(zero.responses)
    )
    errors = robust.prediction_errors(check, background=0 * u.uGal)
    ordinary = quadratic.prediction_errors(check, background=0 * u.uGal)

    # For a clipped visit, two good readings balance unit score at -3.5.
    # Midlatitude interpolates equally between the equator and the pole.
    # The shared zero cancels. Allow for the 1e-10 weight stopping rule.
    assert quadratic.huber is None and robust.chi_square is None
    assert robust.huber.groups == tuple("ABCN")
    assert robust.huber_groups == groups
    assert robust.huber.iterations >= 1
    last = 1 / (disturbance - 0.5) if disturbance else 1
    assert_allclose(robust.huber.weights, [1, 1, last, 1], atol=1e-10, rtol=0)
    assert errors.ids == ("M",)
    assert_allclose(
        errors.values.nominal.m_as(u.uGal),
        -0.25 if disturbance else 0,
        atol=1e-9,
        rtol=0,
    )
    assert_allclose(
        ordinary.values.nominal.m_as(u.uGal), -disturbance / 6, atol=2e-12, rtol=0
    )
    n_good = 2 if disturbance else 3
    expected = 0.5**2 + (1 + 1 / n_good) / 4
    assert_allclose(
        errors.values.covariance(errors.values).m_as(u.uGal**2),
        expected,
        atol=1e-10,
        rtol=0,
    )


@pytest.mark.parametrize("cutoff, distance", [(1, 1), (None, 1.345)])
def test_no_local_covariance_at_a_huber_cutoff(cutoff, distance):
    # Two visits bracket the equatorial value at the chosen or default limit.
    training = block(
        {"A": site("E", 0), "B": site("E", 0), "C": site("N", 90)},
        Quantity([-4 - distance, -4 + distance, 20] * u.uGal, uncertainty=1),
    )
    with pytest.raises(ValueError, match="cutoff"):
        fit(training, huber_groups={k: k for k in "ABC"}, cutoff=cutoff)


def test_small_cross_group_covariance_after_independent_calibrations():
    # The two 1 µGal calibrations contribute no cross-covariance. The
    # common zero and independent readings each add 2⁻⁴⁸ µGal² per site,
    # leaving a correlation of 1/2 once the calibrations are removed.
    sigma = 2.0**-24
    calibration = Quantity([0, 0] * u.uGal, uncertainty=1)
    zero = Quantity(0 * u.uGal, uncertainty=sigma)
    readings = Quantity([-4, 20] * u.uGal, uncertainty=sigma)
    gravity = block(
        {"E": site("E", 0), "N": site("N", 90)}, readings + calibration + zero
    )
    groups = {"E": "E", "N": "N"}

    with pytest.raises(ValueError, match="Cross-group"):
        fit(gravity, huber_groups=groups, shared_sources=tuple(calibration.responses))

    # Declaring the zero leaves independent errors. Two sites determine
    # both modes exactly, so neither reading is downweighted.
    sources = (*calibration.responses, *zero.responses)
    result = fit(gravity, huber_groups=groups, shared_sources=sources)
    assert result.huber.weights.tolist() == [1, 1]

    # A change dp in the polar zonal response leaves c - a/2 fixed
    # and requires dc + da = -a dp. With a = 16 µGal the derivative
    # follows directly. Allow rounding in the two-row solve and inverse.
    assert_allclose(result.huber.parameters, [4, 16], atol=2e-14, rtol=0)
    assert_allclose(
        result.huber.sensitivity().design_gain(1)[:, 1],
        [-16 / 3, -32 / 3],
        atol=2e-14,
        rtol=0,
    )


def test_shared_background_does_not_hide_small_reading_errors():
    # Adding either small variance to 1 µGal² loses it in binary64.
    # Removing the background still leaves a correlation of 1/2.
    sigma = 2.0**-28
    background = Quantity(0 * u.uGal, uncertainty=1)
    zero = Quantity(0 * u.uGal, uncertainty=sigma)
    gravity = block(
        {"E": site("E", 0), "N": site("N", 90)},
        Quantity([-4, 20] * u.uGal, uncertainty=sigma) + zero,
    )
    groups = {"E": "equator", "N": "pole"}
    sources = tuple(background.responses)

    with pytest.raises(ValueError, match="Cross-group"):
        fit(gravity, background, huber_groups=groups, shared_sources=sources)
    shared = (*sources, *zero.responses)
    result = fit(gravity, background, huber_groups=groups, shared_sources=shared)

    # Both common offsets cancel in a = 2(N - E)/3. Allow for roundoff
    # in the two-row inverse and propagation of the independent errors.
    assert_allclose(
        result.coefficients[1].uncertainty.std.m_as(u.uGal),
        np.sqrt(8) * sigma / 3,
        rtol=2e-14,
        atol=0,
    )


def test_huber_rejects_a_zero_numerically_indistinguishable_from_the_monopole():
    # At a common radius both the monopole and an additive zero have
    # constant response. A 10⁸ ratio to the reading noise leaves the
    # Gaussian penalty too small to resolve that direction in binary64.
    zero = Quantity(0 * u.uGal, uncertainty=1)
    training = block(
        {"E": site("E", 0), "M": site("M", 45), "N": site("N", 90)},
        Quantity([-4, 8, 20] * u.uGal, uncertainty=1e-8) + zero,
    )

    with pytest.raises(RankError):
        fit(
            training,
            huber_groups={"N": 1, "E": 2, "M": 3},
            shared_sources=tuple(zero.responses),
        )


def test_labelled_holdout_still_requires_sites_and_observation_rows():
    training = block(
        {"E": site("E", 0), "N": site("N", 90)},
        Quantity([-4, 20] * u.uGal, uncertainty=1),
    )
    check = block({"M": site("M", 45)}, Quantity([9] * u.uGal, uncertainty=1))
    result = fit(training, huber_groups={"N": 1, "E": 2})

    # IDs alone cannot establish independence from the training sites.
    with pytest.raises(ValueError, match="held-out gravity or potential"):
        result.prediction_errors(check.observations, background=0 * u.uGal)

    errors = result.prediction_errors(check, background=0 * u.uGal)
    # Midlatitude bisects the two P₂ values, so 9 - (-4 + 20) / 2 = 1 µGal.
    # Allow for rounding in the two-row solve and spherical coordinates.
    assert_allclose(errors.values.nominal.m_as(u.uGal), [1], atol=2e-14, rtol=0)


def test_joint_order_and_signed_calibration_offsets():
    # Surface rows E, N, U, W measure g then T/R at the equator and pole.
    # With unit noise in µGal the polar pair (3, -4) has radius 5.
    # Clipping at 1 gives a score orthogonal to both field columns.
    design = np.array([[1, -0.5], [1, 1], [1, -1 / 6], [1, 1 / 3]])
    noise = np.array([0.9, 3, -0.7, -4])
    score = np.array([0.9, 0.6, -0.7, -0.8])
    effects = 0.5 * np.array(
        [[1, -1, 0, 1], [0, 1, 1, 0], [-1, 0, 1, -1], [1, 0, -1, -1]]
    )

    # The unit Gaussian penalty requires z = Fᵀ score. Construct readings
    # with that solution before permuting either observations or sources.
    offsets = effects.T @ score
    residuals = effects @ offsets + noise
    y = design @ [4, 12] + residuals
    first, second = Source("scale", True), Source("scale", True)
    values = Quantity.from_responses(
        y * u.uGal,
        {
            first: effects[:, :2],
            second: effects[:, 2:],
            Source("noise", True): np.eye(4),
        },
    )
    gravity = block({"E": site("E", 0), "N": site("N", 90)}, values[:2].to(u.mGal))
    potential = block(
        {"U": site("U", 0), "W": site("W", 90)},
        (values[2:] * (R * u.m)).to(u.cm**2 / u.s**2),
        potential=True,
    )
    groups = {"E": "gravity", "U": "potential", "N": 7, "W": 7}

    result = fit(
        replace(gravity, observations=gravity.observations.take(("N", "E"))),
        potential=replace(
            potential, observations=potential.observations.take(("W", "U"))
        ),
        potential_background=0 * V,
        huber_groups=groups,
        cutoff={"potential": 2, "gravity": 3, 7: 1},
        shared_sources=[second, first],
    )

    assert result.shared_sources == (second, first)
    assert tuple(result.huber_groups) == ("N", "E", "W", "U")
    assert result.huber_groups == groups
    with pytest.raises(TypeError):
        result.huber_groups["N"] = "gravity"
    huber = result.huber
    assert huber.groups == (7, "gravity", "potential")

    # Allow for the 1e-10 relative weight stopping rule propagated
    # through the small joint solve and the conversion of T/R to µGal.
    order = [1, 0, 3, 2]
    assert_allclose(huber.weights, [0.2, 1, 1], atol=1e-10, rtol=0)
    assert_allclose(huber.radii, [5, 0.9, 0.7], atol=1e-9, rtol=0)
    assert_allclose(huber.source_offsets, offsets[[2, 3, 0, 1]], atol=1e-9, rtol=0)
    assert_allclose(huber.residuals, residuals[order], atol=1e-9, rtol=0)
    assert_allclose(
        result.coefficients.nominal.m_as(u.uGal), [4, 12], atol=1e-9, rtol=0
    )
    # Every surface row has unit monopole response, also in a refit.
    assert_allclose(huber.refit([y[order] + 1]), [[5, 12]], atol=1e-9, rtol=0)


def test_shared_sources_must_be_distinct_present_and_known():
    zero = Quantity(0 * u.uGal, uncertainty=1, name="zero")
    unknown = Quantity(0 * u.uGal, name="zero")
    (source,) = zero.responses
    (unresolved,) = unknown.responses
    gravity = block(
        {"E": site("E", 0), "N": site("N", 90)},
        Quantity([-4, 20] * u.uGal, uncertainty=1) + zero,
    )
    groups = {"E": 1, "N": 2}

    for sources in ((source, source), (Source("zero", True),), (unresolved,)):
        with pytest.raises(ValueError, match="sources"):
            fit(gravity, huber_groups=groups, shared_sources=sources)

    with pytest.raises(ValueError, match="Unresolved"):
        fit(gravity, unknown, huber_groups=groups, shared_sources=[unresolved])


def test_shared_disturbance_crosses_observables_and_positions():
    # Scaled readings in µGal. A correlated fault affects the north pair
    # (D, W), with an additional Gaussian calibration shared by all rows.
    y = np.array([-4, 2, 14, 20 + 12, 5 / 3, 8 / 3 - 8])
    s = np.array([0.6, 0.2, -0.3, 0.6, -0.7, 0.5])
    d = np.array([0, 0, 0, 1, 0, -0.5])
    cal = Quantity(0 * u.uGal, uncertainty=1)
    pair = Quantity(0 * u.uGal, uncertainty=1)
    h = Quantity(0 * u.m, uncertainty=1)
    shift = h + cal * (100 * u.m / u.uGal)
    gravity = block(
        {
            "A": site("A", 0),
            "B": site("B", 30),
            "C": site("C", 60),
            "D": site("D", 90, shift + R * u.m),
        },
        Quantity((y[:4] + 100) * u.uGal, uncertainty=1)
        + cal * (s[:4] + 0.2)
        + pair * d[:4],
    )
    potential = block(
        {"U": site("U", 0, 2 * R * u.m), "W": site("W", 90, shift + 2 * R * u.m)},
        Quantity(y[4:] * K * V, uncertainty=K)
        + (cal * s[4:] + pair * d[4:]) * (R * u.m),
        potential=True,
    )
    high = FieldSites(
        {"X": site("X", 0, 3 * R * u.m), "Y": site("Y", 45, shift + R * u.m)}
    )
    measured = Quantity([3 + K * 3.75] * V, uncertainty=0.75 * K) + cal * (
        1.5 * R * u.m
    )
    tie = GravityRow("difference", ("X", "Y"), (-1, 1), ("start", "end"))
    check = PotentialObservations(
        high, ObservationVector(["dv"], measured), {"dv": tie}, "zero tide", "static"
    )
    background = ObservationVector(high.ids, Quantity.exact([2, 5] * V))
    groups = {"W": "pair", "D": "pair", **{k: k for k in "UABC"}}
    options = dict(
        background=cal * 0.2 + 100 * u.uGal,
        potential=potential,
        potential_background=0 * V,
        huber_groups=groups,
        cutoff={"pair": 1.5, **{k: 5 for k in "ABCU"}},
    )

    with pytest.raises(ValueError, match="Cross-group"):
        fit(gravity, **options)
    result = fit(gravity, shared_sources=tuple(cal.responses), **options)
    errors = result.prediction_errors(check, background=background)
    assert result.huber.groups == ("A", "B", "C", "pair", "U")
    assert result.huber.weights[3] < 0.25
    assert errors.values.nominal.units == V
    outputs = Quantity.stack(
        [
            *result.coefficients,
            result.residuals.values[3],
            result.potential_residuals.values[1] / (R * u.m),
            errors.values[0] / (R * u.m),
        ]
    )

    # Independently solve the score equations with a Gaussian calibration
    # penalty, using only the two-row covariance of the disturbed pair.
    noise = np.eye(6) + np.outer(d, d)
    north = [3, 5]
    pair_cov = noise[np.ix_(north, north)]

    def direct(dy=0, dh=0, dc=0):
        change = dh + 100 * dc
        q, t = R / (R + change), R / (2 * R + change)
        design = np.array(
            [
                [1, -0.5],
                [1, -1 / 8],
                [1, 5 / 8],
                [q**2, q**4],
                [0.5, -1 / 48],
                [t, t**3 / 3],
            ]
        )
        values = y + dy + dc * s

        def score(state):
            residual = values - design @ state[:2] - s * state[2]
            v = np.linalg.solve(pair_cov, residual[north])
            radius = np.sqrt(residual[north] @ v)
            residual = np.clip(residual, -5, 5)
            residual[north] = v * (1.5 / max(1.5, radius))
            return [*(design.T @ residual), s @ residual - state[2]]

        solution = root(score, [4, 16, 0], tol=1e-11)
        assert solution.success
        beta = solution.x[:2]
        observed = values - design @ beta
        tie = np.array([q - 1 / 3, q**3 / 12 + 1 / 162])
        return np.array([*beta, *observed[north], 3.75 + 1.5 * dc - tie @ beta])

    # Centred differences of the direct fit include the changing group
    # weight. Steps of 1e-4 µGal and 50 m balance cancellation against
    # second-order truncation for the O(10) µGal signals at Earth radius.
    gain = np.column_stack(
        [(direct(step) - direct(-step)) / 2e-4 for step in 1e-4 * np.eye(6)]
    )
    height = (direct(dh=50) - direct(dh=-50)) / 100
    calibration = (direct(dc=1e-4) - direct(dc=-1e-4)) / 2e-4
    expected = (
        gain @ noise @ gain.T
        + np.outer(height, height)
        + np.outer(calibration, calibration)
    )
    expected[-1, -1] += 0.75**2
    assert_allclose(outputs.nominal.m_as(u.uGal), direct(), atol=1e-9, rtol=0)
    assert_allclose(
        outputs.covariance(h).m_as(u.uGal * u.m), height, atol=5e-14, rtol=0
    )
    assert_allclose(
        outputs.covariance(cal).m_as(u.uGal**2), calibration, atol=5e-9, rtol=0
    )
    assert_allclose(
        outputs.covariance(outputs).m_as(u.uGal**2), expected, atol=1e-8, rtol=0
    )


@pytest.mark.parametrize("parent", ["raw-A", "A"])
def test_group_membership_follows_rows_and_physical_parents(parent):
    gravity = block(
        {"A": site("A", 0), "B": site("B", 30), "C": site("C", 90)},
        Quantity([-4, 4, 20] * u.uGal, uncertainty=1),
    )
    groups = {"A": "ab", "B": "ab", "C": 2}
    limits = {2: 4, "ab": 5}
    common = replace(gravity.rows["B"], parents=(parent, "raw-B"))
    data = replace(gravity, rows={**gravity.rows, "B": common})

    with pytest.raises(ValueError, match="parent"):
        fit(data, huber_groups={**groups, "B": "b"})
    with pytest.raises(ValueError, match="group for every"):
        fit(data, huber_groups={"A": "a"})
    with pytest.raises(ValueError, match="group for every"):
        fit(data, huber_groups={**groups, "extra": 2}, cutoff=limits)
    with pytest.raises(ValueError, match="multi-row"):
        fit(data, huber_groups=groups)
    with pytest.raises(ValueError, match="cutoff"):
        fit(data, huber_groups=groups, cutoff={"ab": 1})
    # A floating-point key compares equal to 2 but is not a group label.
    with pytest.raises(ValueError, match="cutoff"):
        fit(data, huber_groups=groups, cutoff={"ab": 5, 2.0: 4})
    with pytest.raises(ValueError, match="group-labelled"):
        fit(data, huber_groups=groups, cutoff=[5, 4])
    with pytest.raises(ValueError, match="Huber groups"):
        fit(data, cutoff=1)
    unrelated = Quantity(0 * u.uGal, uncertainty=1)
    with pytest.raises(ValueError, match="sources"):
        fit(
            data,
            huber_groups=groups,
            cutoff=limits,
            shared_sources=tuple(unrelated.responses),
        )

    reordered = replace(data, observations=data.observations.take(tuple("CBA")))
    with pytest.raises(ValueError, match="parent"):
        fit(reordered, huber_groups={**groups, "B": "b"})
    robust = fit(reordered, huber_groups=groups, cutoff=limits)
    delta = robust.coefficients - fit(data).coefficients
    assert robust.huber.groups == (2, "ab")
    # All residuals are quadratic. Only roundoff in the small dense solve
    # and in projecting the same signed sources can change the result.
    assert_allclose(delta.nominal.m_as(u.uGal), 0, atol=2e-12)
    assert_allclose(delta.uncertainty.std.m_as(u.uGal), 0, atol=2e-12)


def test_training_and_held_out_blocks_cannot_reuse_evidence():
    training = block(
        {"A": site("equator", 0), "B": site("pole", 90)},
        Quantity([-4, 20] * u.uGal, uncertainty=1),
    )
    potential = block(
        {"V": site("V", 30)}, Quantity([1] * V, uncertainty=K), potential=True
    )
    # Neither block may use an observation from the other as a parent,
    # even when their raw acquisition IDs are disjoint.
    derived = replace(potential.rows["V"], parents=("A",))
    with pytest.raises(ValueError, match="Reused parent"):
        fit(
            training,
            potential=replace(potential, rows={"V": derived}),
            potential_background=0 * V,
        )
    copied = replace(training.rows["A"], parents=("V",))
    with pytest.raises(ValueError, match="Reused parent"):
        fit(
            replace(training, rows={**training.rows, "A": copied}),
            potential=potential,
            potential_background=0 * V,
        )

    result = fit(training, potential=potential, potential_background=0 * V)
    check = block({"M": site("middle", 45)}, Quantity([8] * u.uGal, uncertainty=1))

    def errors(held):
        return result.prediction_errors(held, background=0 * u.uGal)

    with pytest.raises(ValueError, match="observation"):
        errors(training)
    copy = replace(check.rows["M"], parents=("raw-V",))
    with pytest.raises(ValueError, match="parent"):
        errors(replace(check, rows={"M": copy}))
    with pytest.raises(ValueError, match="physical site"):
        errors(replace(check, sites=FieldSites({"M": site("equator", 45)})))
    with pytest.raises(ValueError, match="Coincident"):
        errors(replace(check, sites=FieldSites({"M": site("alias", 30)})))
    with pytest.raises(ValueError, match="radial"):
        errors(replace(check, observable="gravity-magnitude"))
    with pytest.raises(ValueError, match="common"):
        errors(replace(check, tide_system="mean-tide"))
