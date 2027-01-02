"""Reference-date invariance of a noisy, asymmetrically weighted dated fit."""

from datetime import UTC, datetime, timedelta
from math import cos, pi, sin

import numpy as np
import pytest
from thegeodesy import u

from pygeoid.estimation._annual_trend import _dated_trend

REFERENCE = datetime(2024, 2, 29, 6)
EPOCHS = (
    datetime(2023, 8, 11, 12),
    datetime(2023, 10, 19, 18),
    datetime(2024, 1, 5),
    datetime(2024, 2, 29, 6),
    datetime(2024, 5, 17, 9),
    datetime(2024, 7, 4),
    datetime(2024, 9, 22, 12),
    datetime(2024, 12, 2),
    datetime(2025, 3, 18, 3),
    datetime(2025, 6, 28),
)
MONTHS = tuple((d.year, d.month) for d in EPOCHS)
# The first timestamp is exactly the included left boundary; other epochs
# lie inside unequal declared windows. Do not infer month midpoints.
WINDOWS = tuple(
    (t if i == 0 else t - timedelta(days=i + 1), t + timedelta(days=2))
    for i, t in enumerate(EPOCHS)
)
WEIGHTS = np.array([2.0, 19.0, 3.0, 13.0, 1.0, 7.0, 31.0, 4.0, 17.0, 5.0])
VALID = np.array([True, True, True, True, False, True, True, True, True, True])
# Independent numerical tolerance for well-conditioned four-column WLS:
# a few hundred binary64 ulps on an O(10) mm coefficient scale.
ATOL = 2e-12


def design(epochs, reference):
    # Independent direct civil elapsed times and unreduced sin/cos basis.
    t = np.array([(q - reference).total_seconds() / 31557600 for q in epochs])
    return np.column_stack((np.ones(len(t)), t, np.sin(2 * pi * t), np.cos(2 * pi * t)))


def data():
    x = design(EPOCHS, REFERENCE)
    y = x @ np.array([2.0, -3.0, 4.0, -5.0]) + np.array(
        [0.31, -0.22, 0.18, -0.07, 0.5, -0.35, 0.29, -0.14, 0.03, 0.27]
    )
    y[~VALID] = np.nan
    return y


def fit(reference, y, **changes):
    return _dated_trend(
        MONTHS,
        EPOCHS,
        y * u.mm,
        **(
            dict(reference=reference, weights=WEIGHTS, valid=VALID, windows=WINDOWS)
            | changes
        ),
    )


@pytest.mark.parametrize("shift_days", [137.5, -270.25])
def test_dated_shift_rotation_slope_and_predictions(shift_days):
    y = data()
    x = design(EPOCHS, REFERENCE)
    root = np.sqrt(WEIGHTS[VALID])
    weighted = x[VALID] * root[:, None]
    # Independent SVD weighted fit at the old reference. Data include
    # asymmetric weights and non-model perturbations, so fitting the
    # four original generating parameters is not the correct oracle.
    beta = np.linalg.lstsq(weighted, y[VALID] * root, rcond=None)[0]
    unweighted = np.linalg.lstsq(x[VALID], y[VALID], rcond=None)[0]
    assert abs(beta[1] - unweighted[1]) > 1e-3
    shifted = REFERENCE + timedelta(days=shift_days)
    delta = shift_days / 365.25
    angle = 2 * pi * delta
    c, s = cos(angle), sin(angle)
    # t_old=t_new+delta. Expand sin/cos(angle+t_new):
    # intercept'=intercept+slope*delta; slope unchanged;
    # sine'=sine*c-cosine*s, cosine'=sine*s+cosine*c.
    rotation = np.array([[1, delta, 0, 0], [0, 1, 0, 0], [0, 0, c, -s], [0, 0, s, c]])
    expected = rotation @ beta
    a, b = fit(REFERENCE, y), fit(shifted, y)
    assert a[:4] == (MONTHS, EPOCHS, WINDOWS, REFERENCE)
    assert b[:4] == (MONTHS, EPOCHS, WINDOWS, shifted)
    fa, unit_a, mask_a, _ = a[-1]
    fb, unit_b, mask_b, _ = b[-1]
    assert unit_a == unit_b == u.mm
    np.testing.assert_array_equal(mask_a, VALID)
    np.testing.assert_array_equal(mask_b, VALID)
    np.testing.assert_allclose(fa.parameters, beta, rtol=0, atol=ATOL)
    np.testing.assert_allclose(fb.parameters, expected, rtol=0, atol=ATOL)
    assert fb.parameters[1] == pytest.approx(beta[1], abs=ATOL, rel=0)
    # Include withheld observation and new dates (before and after
    # observations) as prediction sites; they never enter either fit.
    prediction_epochs = (*EPOCHS, datetime(2023, 3, 1), datetime(2026, 1, 17, 18))
    xa = design(prediction_epochs, REFERENCE)
    xb = design(prediction_epochs, shifted)
    expected_predictions = xa @ beta
    np.testing.assert_allclose(
        xa @ fa.parameters, expected_predictions, rtol=0, atol=ATOL
    )
    np.testing.assert_allclose(
        xb @ fb.parameters, expected_predictions, rtol=0, atol=ATOL
    )
    # Independent parameter covariance for known inverse-variance weights
    # and its congruence under the same origin change.
    covariance = np.linalg.inv(weighted.T @ weighted)
    np.testing.assert_allclose(fa.covariance, covariance, rtol=0, atol=ATOL)
    np.testing.assert_allclose(
        fb.covariance, rotation @ covariance @ rotation.T, rtol=0, atol=ATOL
    )


def test_invalid_reference_and_excluded_right_boundary():
    y = data()
    with pytest.raises(ValueError, match="reference"):
        fit(REFERENCE.replace(tzinfo=UTC), y)
    with pytest.raises(ValueError, match="reference"):
        fit(REFERENCE.replace(fold=1), y)
    invalid = list(WINDOWS)
    invalid[0] = (EPOCHS[0] - timedelta(days=1), EPOCHS[0])
    with pytest.raises(ValueError, match="coverage"):
        fit(REFERENCE, y, windows=invalid)
