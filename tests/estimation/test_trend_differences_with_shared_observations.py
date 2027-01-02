from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from thegeodesy import u

from pygeoid.estimation._annual_trend import _dated_trend
from pygeoid.estimation._trend_contrasts import _trend_contrasts


def _design(epochs, reference):
    t = np.array([(q - reference).total_seconds() / 86400 / 365.25 for q in epochs])
    return np.column_stack(
        (np.ones(len(t)), t, np.sin(2 * np.pi * t), np.cos(2 * np.pi * t))
    )


def _case():
    epochs = tuple(datetime(2020 + i // 12, i % 12 + 1, 15) for i in range(18))
    months = tuple((q.year, q.month) for q in epochs)
    windows = tuple((q - timedelta(days=4), q + timedelta(days=4)) for q in epochs)
    reference = datetime(2020, 4, 4, 12)
    A = _design(epochs, reference)
    weights = np.arange(1, 19, dtype=float)
    y1 = A @ [2.0, 3.0, 5.0, -7.0] + 0.04 * np.arange(18) ** 0.7
    y2 = A @ [1.0, 2.0, -3.0, 4.0] + 0.03 * np.arange(18) ** 0.8
    m1, m2 = np.arange(18) < 12, np.arange(18) >= 6
    # Each source is a raw month observation; use a weighted reference
    # shared across fits (including the first month outside right support).
    raw = np.eye(18)
    ref = 0.25 * raw[0] + 0.75 * raw[8]
    modes = raw - ref
    keys = tuple(f"observation-{i}" for i in range(18))
    left = _dated_trend(
        months,
        epochs,
        y1 * u.mm,
        reference=epochs[0],
        weights=weights,
        valid=m1,
        windows=windows,
    )
    right = _dated_trend(
        months,
        epochs,
        y2 * 0.001 * u.m,
        reference=epochs[10],
        weights=weights,
        valid=m2,
        windows=windows,
    )
    kw = dict(
        ids=("left", "right"),
        reference=reference,
        periods=(365.25 * u.day, (365.25 * 86400) * u.s),
        conventions=("civil-365.25-day-sine-cosine",) * 2,
        left_modes={k: modes[:, i] * u.mm for i, k in enumerate(keys)},
        right_modes={k: modes[:, i] * 0.001 * u.m for i, k in enumerate(keys)},
    )

    def refit(y, mask):
        root = np.sqrt(weights[mask])
        values = np.asarray(y)[mask]
        if values.ndim == 2:
            root = root[:, None]
        return np.linalg.lstsq(
            A[mask] * np.sqrt(weights[mask, None]), values * root, rcond=None
        )[0][1:]

    nominal = refit(y1, m1) - refit(y2, m2)
    response = refit(modes, m1) - refit(modes, m2)
    return left, right, kw, nominal, response


def test_partial_month_support_and_common_reference():
    left, right, kw, nominal, response = _case()
    actual = _trend_contrasts(left, right, **kw)
    fields = ("rate", "annual_sine", "annual_cosine")
    units = (u.mm / u.year, u.mm, u.mm)
    assert actual.ids == kw["ids"]
    assert actual.reference == kw["reference"]
    assert len(actual.support[0]) == len(actual.support[1]) == 12
    assert len(set(actual.support[0]) & set(actual.support[1])) == 6
    assert actual.sources == tuple(kw["left_modes"])
    # Independent fit at the common origin with SVD. Small binary64
    # roundoff budget for well-conditioned four-column design.
    np.testing.assert_allclose(
        [actual.changes[k].m_as(unit) for k, unit in zip(fields, units)],
        nominal,
        atol=3e-12,
        rtol=0,
    )
    np.testing.assert_allclose(
        [actual.responses[k].m_as(unit) for k, unit in zip(fields, units)],
        response,
        atol=3e-12,
        rtol=0,
    )
    expected = response @ response.T
    for i, k in enumerate(fields):
        for j, other in enumerate(fields):
            assert actual.covariance[k, other].m_as(
                units[i] * units[j]
            ) == pytest.approx(expected[i, j], abs=3e-12, rel=0)
    # Same fit/sources gives exact cancellation, despite separate labels.
    zero = _trend_contrasts(left, left, **(kw | {"right_modes": kw["left_modes"]}))
    for k in fields:
        assert zero.changes[k].magnitude == 0
        assert np.all(zero.responses[k].magnitude == 0)
        assert zero.covariance[k, k].magnitude == 0


def test_disjoint_sources_and_validation():
    left, right, kw, *_ = _case()
    a = _trend_contrasts(left, right, **(kw | {"left_modes": {}, "right_modes": {}}))
    assert a.sources == ()
    assert a.responses["rate"].shape == (0,)
    assert a.covariance["rate", "rate"].magnitude == 0
    masked = np.full(18, np.nan)
    masked[:12] = 1
    b = _trend_contrasts(
        left, right, **(kw | {"left_modes": {"only": masked * u.mm}, "right_modes": {}})
    )
    assert b.sources == ("only",)
    for invalid in (
        {"periods": (365 * u.day, 365.25 * u.day)},
        {"conventions": ("other", kw["conventions"][1])},
        {"reference": datetime(2020, 1, 1, tzinfo=UTC)},
        {"left_modes": {"bad": np.ones(17) * u.mm}},
        {"left_modes": {"bad": np.full(18, np.nan) * u.mm}},
    ):
        with pytest.raises(ValueError):
            _trend_contrasts(left, right, **(kw | invalid))
    with pytest.raises(ValueError, match="estimable"):
        _trend_contrasts(None, right, **kw)


def test_ordered_labels_and_real_period_required():
    left, right, kw, *_ = _case()
    for invalid in (
        {"ids": "ab"},
        {"ids": {"a", "b"}},
        {"periods": ((365.25 + 0j) * u.day, 365.25 * u.day)},
    ):
        with pytest.raises(ValueError):
            _trend_contrasts(left, right, **(kw | invalid))


def test_nonzero_trend_response_cannot_have_zero_variance():
    left, right, kw, *_ = _case()
    kw.update(left_modes={"source": 1e-200 * np.arange(18) * u.mm}, right_modes={})
    with pytest.raises(ValueError):
        _trend_contrasts(left, right, **kw)
