import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.analysis import RankError

from pygeoid.estimation._annual_trend import _annual_trend


def test_fit():
    d = np.array([0, 31, 92, 150, 220, 340, 410, 520.0])
    t = d / 365.25
    y = 2 + 3 * t + 4 * np.sin(2 * np.pi * t) - 5 * np.cos(2 * np.pi * t)
    kw = dict(
        origin=0 * u.day,
        weights=np.arange(1, 9) * 100.0,
        valid=[True, True, False, True, True, True, True, True],
    )
    fit, unit, mask, phase = _annual_trend(d * u.day, y * u.m, **kw)
    np.testing.assert_allclose(fit.parameters, [2, 3, 4, -5], rtol=0, atol=1e-12)
    assert unit == u.m and mask.sum() == 7
    assert phase.m_as(u.rad) == pytest.approx(np.arctan2(-5, 4))
    shifted, *_ = _annual_trend(
        d * u.day, y * u.m, **(kw | {"origin": 365.25 / 4 * u.day})
    )
    np.testing.assert_allclose(shifted.parameters, [2.75, 3, 5, 4], rtol=0, atol=1e-12)
    assert _annual_trend(d * u.day, (2 + 3 * t) * u.m, **kw)[-1] is None
    with pytest.raises((RankError, ValueError)):
        _annual_trend(d * 0 * u.day, y * u.m, **kw)


def test_phase_precision_and_weighted_residuals():
    times = np.array([0, 31, 92, 150, 220, 340, 410, 520.0])
    years = times / 365.25
    kw = dict(origin=0 * u.day, weights=np.full(8, 1e40), valid=[True] * 8)
    assert _annual_trend(times * u.day, (2 + 3 * years) * u.m, **kw)[-1] is None

    y = np.array([3.0, 1.0, 2.0, np.nan, 3.0, 7.0, -1.0, 2.0])
    w = np.arange(1.0, 9.0)
    valid = np.isfinite(y)
    fit, *_ = _annual_trend(
        times * u.day, y * u.m, origin=0 * u.day, weights=w, valid=valid
    )
    design = np.column_stack(
        [
            np.ones_like(years),
            years,
            np.sin(2 * np.pi * years),
            np.cos(2 * np.pi * years),
        ]
    )[valid]
    weighted = design * np.sqrt(w[valid, None])
    expected = np.linalg.lstsq(weighted, y[valid] * np.sqrt(w[valid]), rcond=None)[0]
    np.testing.assert_allclose(fit.parameters, expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        fit.covariance, np.linalg.inv(weighted.T @ weighted), rtol=0, atol=1e-12
    )


def test_half_year_sampling_does_not_resolve_sine():
    # sin(k*pi) contributes only round-off, even across the origin.
    times = (np.arange(8) - 2) * (365.25 / 2)
    with pytest.raises(RankError):
        _annual_trend(
            times * u.day,
            np.ones(8) * u.m,
            origin=0 * u.day,
            weights=np.ones(8),
            valid=[True] * 8,
        )
