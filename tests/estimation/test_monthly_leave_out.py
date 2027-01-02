"""Independent reference sensitivity and fixed-coverage checks."""

from datetime import datetime, timedelta

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.estimation._monthly_leave_out import _monthly_leave_out
from pygeoid.models import GravityModel

JAN, FEB, MAR, APR, MAY = (datetime(2024, m, 1) for m in range(1, 6))
DAY = 86400


def model(c, s=0):
    return GravityModel(
        name="Synthetic",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics([1, 0, c], [0, 0, s]),
        errors={"formal": Harmonics([0, 0, 1], [0, 0, 1])},
    )


def test_two_month_endpoint_and_retained_fixed_coverage():
    rows = [
        ("Jan", model(1, -2), JAN, FEB, [(JAN, FEB)]),
        ("Feb", model(5, 6), FEB, MAR, [(FEB, MAR)]),
    ]
    result = _monthly_leave_out(
        rows, start=JAN, end=MAR, weighting="calendar", gap_policy="reject"
    )
    assert result.interval == (JAN, MAR) and result.coverage_fraction == 1
    assert result.observed_seconds == 60 * DAY
    assert [o.month for o in result.omissions] == ["Jan", "Feb"]
    original = np.array([(31 * 1 + 29 * 5) / 60, (31 * -2 + 29 * 6) / 60])
    for o, weights, days, expected in zip(
        result.omissions,
        [(0, 29 / 60), (31 / 60, 0)],
        [29, 31],
        [(5, 6), (1, -2)],
        strict=True,
    ):
        np.testing.assert_allclose(o.fixed_weights, weights, rtol=0, atol=2e-16)
        assert o.retained_weight == pytest.approx(days / 60, abs=2e-16)
        assert o.coverage_fraction == pytest.approx(days / 60, abs=2e-16)
        assert o.observed_seconds == days * DAY
        assert o.reference[0] == ("Jan", "Feb")
        np.testing.assert_array_equal(
            o.reference[1], [0, 1] if o.month == "Jan" else [1, 0]
        )
        mean = o.reference[2]
        np.testing.assert_array_equal(
            [mean.coefficients.cosine[2], mean.coefficients.sine[2]], expected
        )
        np.testing.assert_allclose(
            [o.change.cosine[2], o.change.sine[2]],
            np.asarray(expected) - original,
            rtol=0,
            atol=2e-15,
        )
        assert not mean.errors and mean.frame == "F" and mean.tide_system == "zero-tide"


@pytest.mark.parametrize(
    "weighting,raw",
    [
        ("duration", [2, 3, 4]),
        ("calendar", [30, 29, 31]),
        ("equal", [1, 1, 1]),
    ],
)
def test_unequal_clipped_spans_and_outside_support(weighting, raw):
    start = JAN + timedelta(days=1)
    rows = [
        ("Jan", model(0, 2), JAN, FEB, [(JAN, JAN + timedelta(days=3))]),
        ("Feb", model(3, -1), FEB, MAR, [(FEB, FEB + timedelta(days=3))]),
        ("Mar", model(9, 4), MAR, APR, [(MAR, MAR + timedelta(days=4))]),
        ("Apr", model(40, 5), APR, MAY, [(APR, MAY)]),
    ]
    result = _monthly_leave_out(
        rows, start=start, end=APR, weighting=weighting, gap_policy="skip"
    )
    # Requested nominal duration 90 days, actual arcs total 9 days.
    assert result.observed_seconds == 9 * DAY
    assert result.coverage_fraction == pytest.approx(9 / 90, abs=1e-16)
    assert [s.observed_seconds / DAY for s in result.support] == [2, 3, 4, 0]
    assert [o.month for o in result.omissions] == ["Jan", "Feb", "Mar"]
    values = np.array([[0, 2], [3, -1], [9, 4]])
    weights = np.asarray(raw, dtype=float) / sum(raw)
    expected_base = weights @ values
    for i, o in enumerate(result.omissions):
        fixed = weights.copy()
        fixed[i] = 0
        renormalised = fixed / fixed.sum()
        expected = renormalised @ values
        np.testing.assert_allclose(o.fixed_weights, [*fixed, 0], rtol=0, atol=2e-16)
        np.testing.assert_allclose(
            o.reference[1], [*renormalised, 0], rtol=0, atol=2e-16
        )
        np.testing.assert_allclose(
            [o.change.cosine[2], o.change.sine[2]],
            expected - expected_base,
            rtol=0,
            atol=4e-15,
        )
        assert o.observed_seconds == (9 - [2, 3, 4][i]) * DAY
        assert o.coverage_fraction == pytest.approx((9 - [2, 3, 4][i]) / 90, abs=1e-16)
        assert dict(o.reference[3])["Apr"] is not None
    assert rows[0][1].coefficients.cosine[2] == 0
    assert "formal" in rows[0][1].errors


def test_permanent_gap_and_insufficient_active_support():
    rows = [
        ("Jan", model(1), JAN, FEB, [(JAN, FEB)]),
        ("Feb", None, FEB, MAR, []),
        ("Mar", model(3), MAR, APR, [(MAR, APR)]),
    ]
    result = _monthly_leave_out(
        rows, start=JAN, end=APR, weighting="equal", gap_policy="skip"
    )
    assert [o.month for o in result.omissions] == ["Jan", "Mar"]
    assert all(dict(o.reference[3])["Feb"] is None for o in result.omissions)
    with pytest.raises(ValueError, match="Missing"):
        _monthly_leave_out(
            rows, start=JAN, end=APR, weighting="equal", gap_policy="reject"
        )
    with pytest.raises(ValueError, match="two active"):
        _monthly_leave_out(
            rows, start=JAN, end=MAR, weighting="equal", gap_policy="skip"
        )


def test_small_change_on_shared_background():
    x = 1e-3
    step = np.spacing(x)
    rows = [
        ("Jan", model(x), JAN, FEB, [(JAN, FEB)]),
        ("Feb", model(x + step), FEB, MAR, [(FEB, MAR)]),
    ]
    result = _monthly_leave_out(
        rows, start=JAN, end=MAR, weighting="equal", gap_policy="reject"
    )
    # The rounded baseline may equal an endpoint, but the exact signed
    # sensitivity of the weighted reference is one half-ulp.
    np.testing.assert_array_equal(
        [o.change.cosine[2] for o in result.omissions], [step / 2, -step / 2]
    )
