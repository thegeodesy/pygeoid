from dataclasses import replace
from uuid import UUID

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.metrology import Quantity, Source
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch, Interval

from pygeoid.models import GravityModel, MonthlyGravitySeries

ORIGIN = Epoch(2451545, scale="tt")
DAY = 86400_000_000_000


def day(t):
    return ORIGIN + Interval(t * DAY)


def model(c, s=0):
    return GravityModel(
        name="M",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=1 * u.m**3 / u.s**2,
        radius=1 * u.m,
        coefficients=Harmonics([1, c, 0], [0, 0, s]),
        errors={"formal": Harmonics([0.01, 0.02, 0], [0, 0, 0.03])},
    )


def make_series(constant=False, overlap=False):
    rows = [
        ((2025, 1), (day(0), day(1)), day(0), model(2, 4)),
        (
            (2025, 3),
            (day(0 if overlap else 2), day(5)),
            day(3),
            model(2 if constant else 6, 4 if constant else 8),
        ),
        (
            (2025, 4),
            (day(5), day(6)),
            day(5),
            model(2 if constant else 10, 4 if constant else 12),
        ),
    ]
    return MonthlyGravitySeries.from_models(
        rows[::-1],
        centre="C",
        release="R",
        first=(2025, 1),
        last=(2025, 4),
        min_degree=0,
        max_degree=1,
        complete=True,
    )


def solve(series, **kwargs):
    return series.remove_reference_period(
        **(
            dict(
                first=(2025, 1), last=(2025, 3), weighting="duration", gap_policy="skip"
            )
            | kwargs
        )
    )


def test_unequal_actual_spans_and_epoch_alignment():
    series = make_series()
    out = solve(series)
    assert out.original is series
    assert out.ids == ("2025-01", "2025-03", "2025-04")
    assert out.reference_months == ((2025, 1), (2025, 3))
    assert out.reference_identity is None and out.weighting == "duration"
    assert out.weights == (0.25, 0.75, 0)
    np.testing.assert_array_equal(out.mean.coefficients.cosine, [1, 5, 0])
    np.testing.assert_array_equal(out.mean.coefficients.sine, [0, 0, 7])
    assert out.anomalies.missing_months == ((2025, 2),)
    for src, dst, expected in zip(
        series.months, out.anomalies.months, [-3, None, 1, 5]
    ):
        assert src[:3] == dst[:3]
        if expected is None:
            assert dst.model is None
        else:
            assert dst.model.coefficients.cosine[1] == expected
            assert dst.model.coefficients.sine[2] == expected
            assert not dst.model.errors and src.model.errors["formal"].cosine[1] == 0.02
    assert out.responses == (
        (0.75, -0.75, 0),
        None,
        (-0.25, 0.25, 0),
        (-0.25, -0.75, 1),
    )
    equal = solve(series, weighting="equal")
    assert equal.weights == (0.5, 0.5, 0)
    assert equal.mean.coefficients.cosine[1] == 4
    assert solve(
        series, first=(2025, 4), last=(2025, 4), gap_policy="reject"
    ).weights == (0, 0, 1)


def test_zero_change_and_policy_boundaries():
    series = make_series(constant=True)
    out = solve(series)
    for row in out.anomalies.months:
        if row.model:
            assert not row.model.coefficients.cosine.any()
            assert not row.model.coefficients.sine.any()
    for opts in (
        dict(gap_policy="reject"),
        dict(first=(2024, 12)),
        dict(first=(2025, 2), last=(2025, 2)),
        dict(weighting="calendar"),
    ):
        with pytest.raises(ValueError):
            solve(series, **opts)
    with pytest.raises(ValueError, match="Overlapping"):
        solve(make_series(overlap=True))


def test_shared_mean_responses_and_covariance():
    out = solve(make_series())
    independent = Source("months", True, UUID(int=1))
    common = Source("common", True, UUID(int=2))
    unknown = Source("unresolved", False, UUID(int=3))
    # Deliberately shuffled order: April, January, March. Independent
    # standard uncertainties 3, 1, 2 in that input order; common offset 5.
    ids = ("2025-04", "2025-01", "2025-03")
    q = Quantity.from_responses(
        [10, 2, 6] * u.mm,
        {
            independent: np.diag([3.0, 1.0, 2.0]),
            common: [[5], [5], [5]],
            unknown: [[0], [0], [2]],
        },
    )
    rows = ObservationVector(ids, q, [True, False, False])
    mean, residual = out.remove_observations(rows)
    assert residual.ids == ids and residual.mask == rows.mask
    assert mean.nominal.m_as(u.mm) == 5
    np.testing.assert_array_equal(residual.values.nominal.m_as(u.mm), [5, -3, 1])
    # Reference weights in input order; independently J = I - 1 w^T.
    w = np.array([0, 0.25, 0.75])
    jac = np.eye(3) - w
    expected = jac @ np.diag([3, 1, 2])
    np.testing.assert_array_equal(
        residual.values.responses[independent].toarray(), expected
    )
    np.testing.assert_allclose(
        residual.values.covariance(residual.values, known_only=True).m_as(u.mm**2),
        expected @ expected.T,
    )
    assert (
        residual.values.covariance(residual.values, known_only=True).m_as(u.mm**2)[1, 2]
        < 0
    )
    assert (
        common not in residual.values.responses
        or not residual.values.responses[common].nnz
    )
    np.testing.assert_array_equal(mean.responses[common].toarray(), [[5]])
    np.testing.assert_array_equal(
        residual.values.responses[unknown].toarray(), [[-1.5], [-1.5], [0.5]]
    )
    with pytest.raises(ValueError, match="Masked"):
        out.remove_observations(ObservationVector(ids, q, [False, True, False]))
    with pytest.raises(ValueError, match="monthly observation IDs"):
        out.remove_observations(rows.take(ids[:2]))


def test_supplied_reference_has_distinct_response():
    series = make_series()
    reference = model(4, 6)
    out = series.remove_supplied_reference(reference, identity="independent edition")
    assert out.weights is None and out.reference_months is None
    assert out.reference_identity == "independent edition"
    assert out.mean.errors["formal"].cosine[1] == 0.02
    assert out.responses == ((1, 0, 0, -1), None, (0, 1, 0, -1), (0, 0, 1, -1))
    assert out.anomalies.at_month((2025, 1)).model.coefficients.cosine[1] == -2
    assert out.anomalies.at_month((2025, 4)).model.coefficients.cosine[1] == 6
    source = Source("shared", True, UUID(int=10))
    q = Quantity.from_responses([2, 6, 10] * u.mm, {source: [[3], [3], [3]]})
    mean = Quantity.from_responses(4 * u.mm, {source: [[3]]})
    measured_mean, rows = out.remove_observations(
        ObservationVector(out.ids, q), supplied_mean=mean
    )
    assert measured_mean.nominal.m_as(u.mm) == 4
    assert source not in rows.values.responses or not rows.values.responses[source].nnz
    np.testing.assert_array_equal(rows.values.nominal.m_as(u.mm), [-2, 2, 6])
    with pytest.raises(ValueError):
        out.remove_observations(ObservationVector(out.ids, q))
    with pytest.raises(ValueError):
        series.remove_supplied_reference(
            replace(reference, frame="G"), identity="wrong"
        )


def test_shared_mode_cancels_for_nonbinary_duration_weights():
    out = solve(make_series(), last=(2025, 4))
    unresolved = Source("common", False)
    local = Source("varying", True)
    # The reference durations are 1, 3 and 1 days. The same unknown
    # offset in every month must vanish, even at nonbinary weights.
    q = Quantity.from_responses(
        np.array([1, 2, 3]) * u.mm,
        {unresolved: [[1], [1], [1]], local: [[2**53], [2**53 + 2], [2**53]]},
    )
    mean, residuals = out.remove_observations(ObservationVector(out.ids, q))
    assert mean.responses[unresolved][0, 0] == 1
    modes = residuals.values.responses
    assert unresolved not in modes or not modes[unresolved].nnz
    np.testing.assert_allclose(
        modes[local].toarray().ravel(), [-1.2, 0.8, -1.2], rtol=0, atol=4e-16
    )


def test_supplied_reference_identity_and_comparison():
    from pygeoid.models._external_monthly_reference import _external_monthly_reference

    series = make_series()
    reference = model(4, 6)
    with pytest.raises(ValueError):
        series.remove_supplied_reference(reference, identity=" edition")
    expected = _external_monthly_reference(series, reference, reference_complete=True)
    actual = series.remove_supplied_reference(reference, identity="edition")
    assert actual.mean is expected.selected_reference
    for month, row in zip(actual.anomalies.months, expected.rows, strict=True):
        assert month.month == row.month
        if row.comparison is None:
            assert month.model is None
        else:
            np.testing.assert_array_equal(
                month.model.coefficients.cosine,
                row.comparison.residual.coefficients.cosine,
            )
