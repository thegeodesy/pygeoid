"""Synthetic independent checks for the dated seasonal fit interface."""

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.analysis import RankError

from pygeoid.estimation import SeasonalTrend

REF = datetime(2023, 1, 1, 12)
DAYS = np.array([-47, 0, 32, 95, 154, 218, 304, 410, 461], dtype=float)
WEIGHTS = np.array([100, 20, 300, 40, 500, 60, 700, 80, 900], dtype=float)
VALID = np.array([True, False, True, True, True, False, True, True, True])
TRUE = np.array([10, -2, 3, -4], dtype=float)


def design(days):
    t = np.asarray(days) / 365.25
    return np.column_stack(
        (np.ones_like(t), t, np.sin(2 * np.pi * t), np.cos(2 * np.pi * t))
    )


def setup(days=DAYS):
    dates = [REF + timedelta(days=float(day)) for day in days]
    months = [(d.year, d.month) for d in dates]
    windows = [(d - timedelta(days=1), d + timedelta(days=3)) for d in dates]
    return months, dates, windows


def fit_values(y, *, days=DAYS, reference=REF, weights=WEIGHTS, valid=VALID):
    months, dates, windows = setup(days)
    return SeasonalTrend.fit(
        months,
        dates,
        y * u.cm,
        reference=reference,
        weights=weights,
        valid=valid,
        windows=windows,
    )


def parameters(fit):
    return [
        p.nominal.m_as(unit)
        for p, unit in zip(fit.parameters, fit.parameter_units, strict=True)
    ]


def test_exact_irregular_fit_and_mask():
    y = design(DAYS) @ TRUE
    y[~VALID] = np.nan
    weights = WEIGHTS.copy()
    weights[~VALID] = np.nan
    fit = fit_values(y, weights=weights)
    np.testing.assert_allclose(parameters(fit), TRUE, atol=2e-13, rtol=0)
    assert fit.reference == REF
    months, dates, windows = setup()
    assert fit.months == tuple(months)
    assert fit.epochs == tuple(dates) and fit.windows == tuple(windows)
    assert fit.valid == tuple(VALID)
    assert fit.adjustment.rank == 4
    assert fit.adjustment.degrees_of_freedom == int(VALID.sum()) - 4
    assert fit.rate.nominal.m_as(u.cm / u.day) == pytest.approx(-2 / 365.25, abs=1e-15)
    assert fit.amplitude.m_as(u.cm) == pytest.approx(5, abs=2e-13)
    assert fit.phase.nominal.m_as(u.rad) == pytest.approx(np.arctan2(-4, 3), abs=1e-13)
    assert fit.peak_offset.nominal.m_as(u.day) == pytest.approx(
        (np.arctan2(3, -4) % (2 * np.pi)) / (2 * np.pi) * 365.25, abs=1e-10
    )
    # Original month labels do not need to be consecutive or match an epoch.
    assert (2023, 2) in fit.months and (2023, 3) not in fit.months
    assert not fit.valid[1] and not fit.valid[5]
    future = [REF + timedelta(days=d) for d in (700, -100, 0, 700)]
    pred = fit.predict(future)
    np.testing.assert_allclose(
        pred.nominal.m_as(u.cm),
        design([700, -100, 0, 700]) @ TRUE,
        atol=4e-13,
        rtol=0,
    )
    assert fit.predict(REF).nominal.m_as(u.cm) == pytest.approx(6, abs=1e-13)


def test_noisy_weighted_solution_covariance_and_shared_prediction():
    noise = np.array([0.1, 1, -0.2, 0.3, -0.1, -7, 0.15, 0.01, -0.09])
    y = design(DAYS) @ TRUE + noise
    y[~VALID] = np.nan
    fit = fit_values(y)
    x = design(DAYS)[VALID]
    w = WEIGHTS[VALID]
    # Independently solve the whitened design, and compute expected formal
    # covariance and residual chi-square, with no estimated variance factor.
    white = x * np.sqrt(w[:, None])
    expected = np.linalg.lstsq(white, y[VALID] * np.sqrt(w), rcond=None)[0]
    cov = np.linalg.inv(x.T @ (w[:, None] * x))
    np.testing.assert_allclose(parameters(fit), expected, atol=2e-13, rtol=0)
    np.testing.assert_allclose(fit.adjustment.covariance, cov, atol=2e-14, rtol=0)
    assert fit.adjustment.chi_square == pytest.approx(
        np.sum(w * (y[VALID] - x @ expected) ** 2), abs=2e-12
    )
    for i, a in enumerate(fit.parameters):
        for j, b in enumerate(fit.parameters):
            assert a.covariance(b).m_as(
                fit.parameter_units[i] * fit.parameter_units[j]
            ) == (pytest.approx(cov[i, j], abs=2e-14))
    s, c = expected[2:]
    amp = np.hypot(s, c)
    da = np.array([s, c]) / amp
    dp = np.array([-c, s]) / amp**2
    assert fit.amplitude_measurement.covariance(fit.amplitude_measurement).m_as(
        u.cm**2
    ) == pytest.approx(da @ cov[2:, 2:] @ da, abs=2e-14)
    assert fit.phase.covariance(fit.phase).m_as(u.rad**2) == pytest.approx(
        dp @ cov[2:, 2:] @ dp, abs=2e-14
    )
    assert fit.peak_offset.covariance(fit.peak_offset).m_as(u.day**2) == (
        pytest.approx((365.25 / (2 * np.pi)) ** 2 * (dp @ cov[2:, 2:] @ dp), abs=1e-10)
    )
    assert fit.amplitude_measurement.covariance(fit.rate).m_as(
        u.cm**2 / u.year
    ) == pytest.approx(da @ cov[2:, 1], abs=2e-14)
    dates = [REF + timedelta(days=d) for d in [0, 200, 1000]]
    z = design([0, 200, 1000])
    pred = fit.predict(dates)
    np.testing.assert_allclose(
        pred.nominal.m_as(u.cm), z @ expected, atol=2e-13, rtol=0
    )
    np.testing.assert_allclose(
        pred.covariance(pred).m_as(u.cm**2), z @ cov @ z.T, atol=2e-13, rtol=0
    )
    np.testing.assert_allclose(
        pred.covariance(fit.rate).m_as(u.cm**2 / u.year),
        z @ cov[:, 1],
        atol=2e-14,
        rtol=0,
    )
    scalar = fit.predict(dates[1])
    np.testing.assert_allclose(
        pred.covariance(scalar).m_as(u.cm**2), z @ cov @ z[1], atol=2e-14, rtol=0
    )
    # Different fits are independent unless an externally modelled common
    # error source is supplied (this API does not define such a source).
    assert fit.rate.covariance(fit_values(y).rate).m_as(u.cm**2 / u.year**2) == 0


def test_phase_origin_rotation_and_prediction_invariance():
    y = design(DAYS) @ TRUE
    a = fit_values(y)
    reference = REF + timedelta(days=365.25 / 4)
    b = fit_values(y, reference=reference)
    # With shifted origin, Old sin(theta+pi/2)=cos(theta), old cos=-sin.
    np.testing.assert_allclose(parameters(b), [9.5, -2, 4, 3], atol=2e-13, rtol=0)
    assert b.amplitude.m_as(u.cm) == pytest.approx(a.amplitude.m_as(u.cm), abs=1e-13)
    phase_delta = b.phase.nominal.m_as(u.rad) - a.phase.nominal.m_as(u.rad)
    assert phase_delta == pytest.approx(np.pi / 2, abs=1e-13)
    pred_a, pred_b = a.predict(a.epochs), b.predict(a.epochs)
    np.testing.assert_allclose(
        pred_a.nominal.m_as(u.cm), pred_b.nominal.m_as(u.cm), atol=2e-13, rtol=0
    )
    np.testing.assert_allclose(
        pred_a.covariance(pred_a).m_as(u.cm**2),
        pred_b.covariance(pred_b).m_as(u.cm**2),
        atol=2e-14,
        rtol=0,
    )


def test_unresolved_harmonics_and_zero_amplitude_derivative():
    pure = design(DAYS) @ [5, 2, 0, 0]
    fit = fit_values(pure, weights=np.full(len(DAYS), 1e40))
    assert fit.amplitude.m_as(u.cm) < 1e-12
    assert fit.amplitude_measurement is None
    assert fit.phase is None and fit.peak_offset is None
    assert fit.sine.uncertainty.std.m_as(u.cm) > 0
    # Nonzero but small compared with the largest directional harmonic
    # uncertainty: local amplitude uncertainty exists, phase is withheld.
    small = fit_values(design(DAYS) @ [5, 2, 1e-5, -2e-5])
    assert small.amplitude.m_as(u.cm) == pytest.approx(np.sqrt(5) * 1e-5, abs=1e-13)
    assert small.amplitude_measurement is not None
    assert small.amplitude_measurement.uncertainty.std.m_as(
        u.cm
    ) > small.amplitude.m_as(u.cm)
    assert small.phase is None and small.peak_offset is None


def test_support_and_validation():
    half_year = np.arange(8) * 365.25 / 2
    with pytest.raises(RankError):
        fit_values(np.ones(8), days=half_year, weights=np.ones(8), valid=[True] * 8)
    with pytest.raises(ValueError):
        fit_values(np.ones(9), valid=[True] * 3 + [False] * 6)
    for weights in (np.zeros(9), np.full(9, np.nan), np.ones(9) * u.m):
        with pytest.raises(ValueError):
            fit_values(np.ones(9), weights=weights)
    with pytest.raises(ValueError):
        fit_values(np.full(9, np.nan))
    with pytest.raises(ValueError):
        fit_values(np.ones(9), reference=REF.replace(tzinfo=UTC))
    fit = fit_values(design(DAYS) @ TRUE)
    for dates in (
        [],
        [REF.replace(tzinfo=UTC)],
        [REF.replace(fold=1)],
        ["2025"],
    ):
        with pytest.raises(ValueError):
            fit.predict(dates)
    months, dates, windows = setup()
    with pytest.raises(ValueError, match="month labels"):
        SeasonalTrend.fit(
            [months[0]] * len(months),
            dates,
            np.ones(9) * u.m,
            reference=REF,
            weights=WEIGHTS,
            valid=VALID,
            windows=windows,
        )
    with pytest.raises(ValueError, match="coverage"):
        SeasonalTrend.fit(
            months,
            dates,
            np.ones(9) * u.m,
            reference=REF,
            weights=WEIGHTS,
            valid=VALID,
            windows=[(d - timedelta(days=1), d) for d in dates],
        )


def test_common_weight_scale_and_unsorted_dates():
    y = design(DAYS) @ TRUE + np.linspace(-0.1, 0.1, len(DAYS))
    a = fit_values(y)
    # Independent row labels and timestamps stay in the supplied order.
    b = fit_values(
        y[::-1], days=DAYS[::-1], valid=VALID[::-1], weights=16 * WEIGHTS[::-1]
    )
    assert b.epochs == a.epochs[::-1] and b.valid == a.valid[::-1]
    np.testing.assert_allclose(parameters(a), parameters(b), atol=2e-13, rtol=0)
    np.testing.assert_allclose(
        a.adjustment.covariance, 16 * b.adjustment.covariance, atol=2e-14, rtol=0
    )
    p, q = a.predict(REF), b.predict(REF)
    assert p.covariance(p).m_as(u.cm**2) == pytest.approx(
        16 * q.covariance(q).m_as(u.cm**2), abs=2e-14
    )


def test_seasonal_dates_and_month_labels_must_preserve_input_order():
    months, dates, windows = setup()
    observations = design(DAYS) @ TRUE
    with pytest.raises(ValueError, match="ordered"):
        SeasonalTrend.fit(
            set(months),
            dates,
            observations * u.cm,
            reference=REF,
            weights=WEIGHTS,
            valid=VALID,
            windows=windows,
        )

    fitted = fit_values(observations)
    with pytest.raises(ValueError, match="ordered"):
        fitted.predict(set(dates))
