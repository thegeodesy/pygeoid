from dataclasses import replace
from datetime import UTC, datetime, timedelta
from fractions import Fraction

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models import GravityModel
from pygeoid.models._monthly_weights import _monthly_weights, _observation_reference
from pygeoid.models._reference_period import _reference_period


def day(month, day=1):
    return datetime(2020, month, day)


@pytest.fixture
def rows():
    a = GravityModel(
        name="A",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=1 * u.m**3 / u.s**2,
        radius=1 * u.m,
        coefficients=Harmonics([1], [0]),
    )
    b = replace(a, coefficients=Harmonics([3], [0]))
    d = replace(a, coefficients=Harmonics([5], [0]))
    return [
        ("Feb", a, day(2), day(3), [(day(2, 20), day(3)), (day(2), day(2, 5))]),
        ("Mar", b, day(3), day(4), [(day(3), day(3, 5))]),
        ("Apr", None, day(4), day(5), []),
        ("May", d, day(5), day(6), [(day(5), day(6))]),
    ]


def test_duration_calendar_and_equal_are_distinct(rows):
    # Leap February has 29 days, but only 4 + 10 observed days.
    # March contributes 4 observed days. April is an explicit gap.
    for mode, expected in (
        ("duration", Fraction(14, 18)),
        ("calendar", Fraction(29, 60)),
        ("equal", Fraction(1, 2)),
    ):
        monthly, (feb, mar, apr, may) = _observation_reference(
            rows, start=day(2), end=day(5), weighting=mode, gap_policy="skip"
        )
        assert feb.calendar_seconds == 29 * 86400
        assert feb.observed_seconds == 14 * 86400
        assert feb.observed_windows == ((day(2), day(2, 5)), (day(2, 20), day(3)))
        assert mar.observed_seconds == 4 * 86400
        assert apr.calendar_seconds == 30 * 86400
        assert apr.observed_windows == ()
        assert apr.calendar_weight == apr.equal_weight == 0
        assert may.calendar_window is None
        ids, weights, reference, anomalies, signed = monthly
        assert ids == ("Feb", "Mar", "May")
        # A few binary64 rounding steps in normalisation and centred mean.
        np.testing.assert_allclose(
            weights, [float(expected), float(1 - expected), 0], atol=2e-15, rtol=0
        )
        mean = float(expected + 3 * (1 - expected))
        assert reference.coefficients.cosine[0] == pytest.approx(mean, abs=3e-15)
        assert anomalies[2] == ("Apr", None)
        assert anomalies[3][1].coefficients.cosine[0] == pytest.approx(
            5 - mean, abs=3e-15
        )
        np.testing.assert_allclose(
            signed[3], [-weights[0], -weights[1], 1], atol=2e-15, rtol=0
        )
    with pytest.raises(ValueError, match="Missing reference support"):
        _observation_reference(
            rows, start=day(2), end=day(5), weighting="duration", gap_policy="reject"
        )


def test_reference_inside_one_month(rows):
    # Both endpoints clip arcs; the missing middle dates stay missing.
    start, end = day(2, 3), day(2, 22)
    monthly, (feb, mar, apr, may) = _observation_reference(
        rows, start=start, end=end, weighting="duration", gap_policy="reject"
    )
    assert feb.calendar_seconds == 19 * 86400
    assert feb.observed_seconds == 4 * 86400
    assert feb.observed_windows == ((start, day(2, 5)), (day(2, 20), end))
    assert feb.equal_weight == 1
    assert all(r.observed_seconds == 0 for r in (mar, apr, may))
    np.testing.assert_array_equal(monthly[1], [1, 0, 0])
    # Independent overlap against an explicit calendar-day enumeration.
    observed = set(range(1, 5)) | set(range(20, 30))
    assert feb.observed_seconds == len(observed & set(range(3, 22))) * 86400
    # Match the existing reference operation for a single continuous arc.
    key, model, lo, hi, _ = rows[0]
    continuous = [(key, model, lo, hi, [(lo, hi)])]
    result, _ = _observation_reference(
        continuous, start=start, end=end, weighting="duration", gap_policy="reject"
    )
    baseline, _, _ = _reference_period(
        [(key, model, lo, hi)],
        start=start,
        end=end,
        weighting="duration",
        gap_policy="reject",
    )
    np.testing.assert_array_equal(result[1], baseline[1])
    np.testing.assert_array_equal(
        result[2].coefficients.cosine, baseline[2].coefficients.cosine
    )
    (empty,) = _monthly_weights([rows[0]], start=day(2, 5), end=day(2, 20))
    assert empty.calendar_seconds == 15 * 86400
    assert empty.observed_seconds == empty.equal_weight == empty.calendar_weight == 0
    with pytest.raises(ValueError, match="No reference support"):
        _observation_reference(
            [rows[0]],
            start=day(2, 5),
            end=day(2, 20),
            weighting="duration",
            gap_policy="skip",
        )


@pytest.mark.parametrize(
    "arcs",
    [
        [(day(2), day(2, 5)), (day(2), day(2, 5))],
        [(day(2), day(2, 5)), (day(2, 4), day(2, 6))],
        [(day(2), day(2))],
        [(day(1), day(2, 3))],
        [(day(2).replace(tzinfo=UTC), day(2, 3))],
    ],
)
def test_invalid_arcs_rejected_before_clipping(rows, arcs):
    key, model, lo, hi, _ = rows[0]
    with pytest.raises(ValueError):
        _monthly_weights([(key, model, lo, hi, arcs)], start=day(2, 20), end=day(3))


def test_adjacent_arcs_and_duplicate_solution(rows):
    key, model, lo, hi, _ = rows[0]
    middle = lo + timedelta(microseconds=1)
    (support,) = _monthly_weights(
        [(key, model, lo, hi, [(middle, hi), (lo, middle)])], start=lo, end=hi
    )
    assert support.observed_seconds == 29 * 86400
    with pytest.raises(ValueError, match="repeated nominal month"):
        _monthly_weights([rows[0], ("Other", *rows[0][1:])], start=lo, end=hi)
    with pytest.raises(ValueError, match="Missing solution"):
        _monthly_weights([(key, None, lo, hi, [(lo, hi)])], start=lo, end=hi)
