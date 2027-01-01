from datetime import datetime, timedelta
from math import pi

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.analysis import RankError

from pygeoid.estimation._annual_trend import _annual_trend
from pygeoid.estimation._trend_resolution import _trend_resolution


def declaration(epochs, reference, valid=None, weights=None):
    n = len(epochs)
    return dict(
        months=[(t.year, t.month) for t in epochs],
        epochs=epochs,
        windows=[(t - timedelta(days=5), t + timedelta(days=5)) for t in epochs],
        reference=reference,
        valid=np.ones(n, dtype=bool) if valid is None else valid,
        weights=np.ones(n) if weights is None else weights,
    )


def test_one_month_each_year_trend_is_identifiable_without_annual_terms():
    origin = datetime(2020, 1, 15)
    dates = [origin + timedelta(days=365.25 * i) for i in range(8)]
    contrasts = {
        "rate": [0, 1, 0, 0],
        "level at sampled phase": [1, 0, 0, 1],
        "intercept": [1, 0, 0, 0],
        "sine": [0, 0, 1, 0],
        "cosine": [0, 0, 0, 1],
    }
    r = _trend_resolution(**declaration(dates, origin), contrasts=contrasts)
    assert all(t.month == 1 for t in dates)
    assert r.geometric.rank == r.weighted.rank == 2
    assert np.isinf(r.geometric.condition)
    assert r.geometric.null_scaled.shape == (4, 2)
    # Analytic sampling: sine vanishes, cosine is identical to intercept.
    np.testing.assert_array_equal(r.design[:, 0], r.design[:, 3])
    np.testing.assert_array_equal(r.design[:, 2], np.zeros(8))
    np.testing.assert_array_equal(r.design[:, 1], np.arange(8))
    for name in ("rate", "level at sampled phase"):
        assert r.contrasts[name].geometrically_estimable
        assert r.contrasts[name].weighted_estimable
    for name in ("intercept", "sine", "cosine"):
        assert not r.contrasts[name].geometrically_estimable
        assert not r.contrasts[name].weighted_estimable
    # The existing full annual fit is correctly refused although a rate
    # contrast remains in the design row space.
    with pytest.raises(RankError):
        _annual_trend(
            np.arange(8) * 365.25 * u.day,
            np.arange(8) * u.m,
            origin=0 * u.day,
            weights=np.ones(8),
            valid=np.ones(8, bool),
        )
    # Independent two-column rate+sampled-phase level design is full rank.
    slope = np.linalg.lstsq(r.design[:, :2], 3 + 2 * np.arange(8), rcond=None)[0][1]
    assert slope == pytest.approx(2, abs=2e-15, rel=0)
    # Same annual observations but a quarter-year phase origin rotates
    # the aliased combination. Rate remains identifiable.
    shifted = _trend_resolution(
        **declaration(dates, origin + timedelta(days=365.25 / 4)),
        contrasts={"rate": [0, 1, 0, 0], "sampled level": [1, 0, -1, 0]},
    )
    assert shifted.geometric.rank == 2
    assert shifted.contrasts["rate"].geometrically_estimable
    assert shifted.contrasts["sampled level"].geometrically_estimable


def test_missing_blocks_and_centring_use_actual_dates():
    dates = [datetime(2024 + i // 12, 1 + i % 12, 15, 12) for i in range(24)]
    valid = np.ones(24, dtype=bool)
    valid[4:10] = False
    valid[16:19] = False
    weights = np.arange(1, 25, dtype=float)
    weights[~valid] = np.nan
    distant = datetime(1940, 1, 1)
    centred = datetime(2025, 1, 15, 12)
    a = _trend_resolution(**declaration(dates, distant, valid, weights))
    b = _trend_resolution(**declaration(dates, centred, valid, weights))
    assert a.months == b.months and a.epochs == b.epochs
    np.testing.assert_array_equal(b.valid, valid)
    assert b.active_months == tuple(m for m, v in zip(b.months, valid) if v)
    assert a.geometric.rank == b.geometric.rank == 4
    assert a.weighted.rank == b.weighted.rank == 4
    assert (
        a.contrasts["rate"].weighted_estimable
        and b.contrasts["rate"].weighted_estimable
    )
    assert a.geometric.condition > 20 * b.geometric.condition
    # Independently construct the uncompressed dated design. Angular
    # phases computed directly in years here, rather than modulo days.
    t = np.array([(d - centred).total_seconds() / 86400 / 365.25 for d in dates])[valid]
    direct = np.column_stack(
        [np.ones_like(t), t, np.sin(2 * pi * t), np.cos(2 * pi * t)]
    )
    np.testing.assert_allclose(b.design, direct, atol=2e-15, rtol=0)
    reference = direct / np.array([1, max(1, np.max(np.abs(t))), 1, 1])
    expected = np.linalg.svd(reference, compute_uv=False)
    weighted = np.linalg.svd(
        reference * np.sqrt(weights[valid, None] / np.max(weights[valid])),
        compute_uv=False,
    )
    np.testing.assert_allclose(
        b.geometric.singular_values, expected, rtol=3e-15, atol=0
    )
    np.testing.assert_allclose(b.weighted.singular_values, weighted, rtol=3e-15, atol=0)
    # Independent synthetic rate and the existing actual-date annual fit
    # agree when the diagnostic shows full rank. The diagnostic itself
    # does not access observations or perform an adjustment.
    full_days = np.array([(d - centred).total_seconds() / 86400 for d in dates])
    full_t = full_days / 365.25
    y = 2 + 3 * full_t + 4 * np.sin(2 * pi * full_t) - 5 * np.cos(2 * pi * full_t)
    y[~valid] = np.nan
    fit, *_ = _annual_trend(
        full_days * u.day, y * u.m, origin=0 * u.day, weights=weights, valid=valid
    )
    assert fit.parameters[1] == pytest.approx(3, abs=2e-13, rel=0)
    # A compressed ordinal after masking would have a different elapsed
    # separation across the first missing block.
    assert np.max(np.diff(b.design[:, 1])) > 0.5
    reweighted = _trend_resolution(**declaration(dates, centred, valid, weights * 100))
    np.testing.assert_allclose(
        reweighted.weighted.singular_values,
        b.weighted.singular_values,
        rtol=3e-15,
        atol=0,
    )


def test_nearly_dependent_supplied_seasonal_column_and_cutoff():
    dates = [datetime(2024 + i // 12, 1 + i % 12, 15) for i in range(24)]
    origin = dates[0]
    kw = declaration(dates, origin)
    days = np.array([(d - origin).total_seconds() / 86400 for d in dates])
    phase = 2 * pi * (np.remainder(days, 365.25) / 365.25)
    annual = np.sin(phase)
    exact = _trend_resolution(
        **kw,
        seasonal={"duplicate": annual},
        seasonal_scales={"duplicate": 1},
        contrasts={
            "rate": [0, 1, 0, 0, 0],
            "combined": [0, 0, 1, 0, 1],
            "single": [0, 0, 1, 0, 0],
        },
    )
    assert exact.geometric.rank == 4 and np.isinf(exact.geometric.condition)
    assert exact.contrasts["rate"].geometrically_estimable
    assert exact.contrasts["combined"].geometrically_estimable
    assert not exact.contrasts["single"].geometrically_estimable

    almost = annual + 1e-10 * np.cos(2 * phase)
    near = _trend_resolution(
        **kw,
        seasonal={"nearly dependent": almost},
        seasonal_scales={"nearly dependent": 1},
    )
    assert near.geometric.rank == near.weighted.rank == 5
    # The perturbation defines the anticipated large condition number;
    # no such hard threshold is used by the diagnostic itself.
    assert near.geometric.condition > 1e10
    assert near.geometric.singular_values[-1] > near.geometric.cutoff
    chosen = _trend_resolution(
        **kw,
        seasonal={"nearly dependent": almost},
        seasonal_scales={"nearly dependent": 1},
        rcond=1e-8,
    )
    assert chosen.geometric.rank == 4
    assert chosen.geometric.singular_values[-1] < chosen.geometric.cutoff
    assert not chosen.contrasts["nearly dependent"].geometrically_estimable
    # An explicit unit-amplitude scale exposes a virtually vanished
    # column rather than normalising it to look fully resolved.
    tiny = _trend_resolution(
        **kw, seasonal={"tiny": 1e-17 * np.cos(2 * phase)}, seasonal_scales={"tiny": 1}
    )
    assert tiny.geometric.rank == 4


def test_insufficient_support_and_invalid_declarations():
    origin = datetime(2024, 1, 15)
    dates = [datetime(2024, m, 15) for m in range(1, 7)]
    kw = declaration(dates, origin)
    none = _trend_resolution(
        **(kw | dict(valid=[False] * 6)),
        contrasts={"zero": [0, 0, 0, 0], "rate": [0, 1, 0, 0]},
    )
    assert none.geometric.rank == 0 and none.geometric.null_scaled.shape == (4, 4)
    assert none.contrasts["zero"].geometrically_estimable
    assert not none.contrasts["rate"].geometrically_estimable
    short = _trend_resolution(
        **(kw | dict(valid=[True, False, True, False, False, False]))
    )
    assert short.geometric.rank == 2 and short.geometric.null_scaled.shape == (4, 2)
    for change in (
        dict(months=[(2024, 1)] * 6),
        dict(reference=origin.replace(fold=1)),
        dict(valid=[1] * 6),
        dict(weights=[1, 1, 0, 1, 1, 1]),
        dict(weights=[1, np.nan, 1, 1, 1, 1]),
        dict(windows=[(d, d) for d in dates]),
        dict(rcond=-1),
        dict(rcond=1),
        dict(seasonal={"extra": np.ones(6)}),
        dict(seasonal={"rate": np.ones(6)}, seasonal_scales={"rate": 1}),
        dict(seasonal={"extra": np.ones(6)}, seasonal_scales={"extra": 0}),
        dict(contrasts={"bad": [1, 2]}),
    ):
        with pytest.raises(ValueError):
            _trend_resolution(**(kw | change))
