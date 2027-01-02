from datetime import datetime, timedelta

import numpy as np
import pytest
from thegeodesy import u

from pygeoid.estimation._annual_trend import _dated_trend
from pygeoid.estimation._basin_trend import _basin_trend
from pygeoid.models._basin_mean import _monthly_basin


def fixture():
    reference = datetime(2020, 1, 1)
    epochs = tuple(datetime(2020, m, 15) for m in (1, 2, 3, 5, 7, 9, 11))
    months = tuple((t.year, t.month) for t in epochs)
    windows = tuple((t - timedelta(days=1), t + timedelta(days=1)) for t in epochs)
    t = np.array([(x - reference).days / 365.25 for x in epochs])
    design = np.column_stack(
        (np.ones_like(t), t, np.sin(2 * np.pi * t), np.cos(2 * np.pi * t))
    )
    # Independent synthetic cell parameters; fixed spatial weights 1:3.
    parameters = np.array([[10, -2, 3, 1], [2, 6, -1, 5]])
    samples = design @ parameters.T
    weights = [1, 0, 2, 4, 1, 2, 3]
    rows = [
        (k, None if i == 1 else samples[i] * u.m, None if i == 1 else [False, False])
        for i, k in enumerate(months)
    ]
    monthly = _monthly_basin(
        rows, [1, 3] * u.m**2, [1, 1], cell_ids=("a", "b"), minimum_coverage=1, unit=u.m
    )
    kw = dict(
        basin="B",
        cell_ids=("a", "b"),
        months=months,
        epochs=epochs,
        windows=windows,
        reference=reference,
        weights=weights,
        unit=u.m,
    )
    return monthly, kw, samples


def test_basin_and_cellwise_fit_commute_fixed_support():
    monthly, kw, samples = fixture()
    r = _basin_trend(monthly, **kw)
    assert r.reason is None
    np.testing.assert_array_equal(r.spatial_weights, [0.25, 0.75])
    np.testing.assert_array_equal(r.valid, [True, False, True, True, True, True, True])
    assert r.coverage[1] is r.effective_areas[1] is None
    assert np.isnan(r.values.m_as(u.m)[1])
    expected = [4, 4, 0, 4]  # One-quarter cell a + three-quarters cell b.
    np.testing.assert_allclose(r.dated[-1][0].parameters, expected, atol=3e-13, rtol=0)
    cell_fits = []
    for column in samples.T:
        fit = _dated_trend(
            kw["months"],
            kw["epochs"],
            column * u.m,
            reference=kw["reference"],
            weights=kw["weights"],
            valid=r.valid,
            windows=kw["windows"],
        )
        cell_fits.append(fit[-1][0].parameters)
    np.testing.assert_allclose(
        r.dated[-1][0].parameters,
        np.array([0.25, 0.75]) @ cell_fits,
        atol=3e-13,
        rtol=0,
    )
    assert not r.spatial_weights.flags.writeable


def test_shifting_coverage_and_missing_epoch_weights_rejected():
    monthly, kw, _ = fixture()
    key = kw["months"][2]
    value, coverage, area, weight = monthly[key]
    # Identical coverage and area do not establish identical cell support.
    with pytest.raises(ValueError, match="Shifting"):
        _basin_trend(monthly | {key: (value, coverage, area, weight[::-1])}, **kw)
    with pytest.raises(ValueError, match="Shifting"):
        _basin_trend(monthly | {key: (value, 0.75, area, weight)}, **kw)
    with pytest.raises(ValueError, match="Temporal weights"):
        _basin_trend(monthly, **(kw | {"weights": [1] * 7}))


def test_inadequate_support_is_not_a_zero_trend():
    monthly, kw, _ = fixture()
    rows = {k: None if i > 1 else monthly[k] for i, k in enumerate(kw["months"])}
    r = _basin_trend(rows, **(kw | {"weights": [1] + [0] * 6}))
    assert r.reason == "insufficient support" and r.dated is None
    assert r.valid.sum() == 1
    assert r.epochs == kw["epochs"] and r.windows == kw["windows"]


def test_unordered_month_keys_cannot_reassign_basin_values():
    monthly, kw, _ = fixture()
    del monthly[kw["months"][1]]
    for field in ("weights", "epochs", "windows"):
        values = kw[field]
        kw[field] = values[:1] + values[2:]
    kw["months"] = set(monthly)
    with pytest.raises(ValueError, match="ordered"):
        _basin_trend(monthly, **kw)
