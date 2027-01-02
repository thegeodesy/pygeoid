"""Clipped civil-time mean with independent trends on either side of a join."""

from datetime import datetime, timedelta
from fractions import Fraction

import numpy as np
import pytest
from thegeodesy import u

from pygeoid.models import GlobalGravityModel, ModelSource, TemporalGravityModel

CONVENTION = "gregorian-julian-year"
JOIN = datetime(2024, 2, 29, 12)
START = datetime(2024, 2, 28, 18)
END = datetime(2024, 3, 2)
COVERAGE_END = datetime(2024, 3, 3, 12)


def _field():
    old = (
        datetime(2024, 2, 26),
        JOIN,
        ("old base", (2e-6, -4e-6)),
        (("old trend", ("linear", (3e-6, -5e-6), datetime(2024, 2, 27, 6), None)),),
    )
    new = (
        JOIN,
        COVERAGE_END,
        ("new base", (-3e-6, 6e-6)),
        (("new trend", ("linear", (-7e-6, 11e-6), datetime(2024, 3, 1, 12), None)),),
    )
    return TemporalGravityModel(
        degree=1,
        entries=(
            ((None, None, ("C00", (1, 0)), ()),),
            ((None, None, ("C10", (0, 0)), ()),),
            (old, new),
        ),
        convention=CONVENTION,
        name="Synthetic",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        source=ModelSource("synthetic", "0" * 64),
    )


def test_clipped_leap_day_mean_with_two_independent_trends():
    model = _field()
    result = model.mean(START, END, convention=CONVENTION)

    # Independent integral of base + rate * elapsed Julian years.
    # Civil days have 86400 seconds, with 365.25 days per Julian year.
    # The two clipped spans last 18 and 36 hours, respectively:
    # old elapsed endpoints are 1.5 and 2.25 days from its origin;
    # new elapsed endpoints are -1 and +0.5 days from its own origin.
    # A linear integral equals its endpoint mean times span duration.
    year = Fraction(1461, 4)
    old_days = (Fraction(3, 2) + Fraction(9, 4)) / 2
    new_days = (Fraction(-1) + Fraction(1, 2)) / 2
    c = (2 + 3 * old_days / year) / 3 + 2 * (-3 - 7 * new_days / year) / 3
    s = (-4 - 5 * old_days / year) / 3 + 2 * (6 + 11 * new_days / year) / 3
    expected = [float(c / 10**6), float(s / 10**6)]

    assert isinstance(result, GlobalGravityModel)
    # Amplitudes are dimensionless and linear rates per Julian year.
    # 2e-20 absolute allows several binary64 rounding units at 1e-6
    # while detecting even a one-hour error in either trend's origin.
    np.testing.assert_allclose(
        [result.coefficients.cosine[2], result.coefficients.sine[2]],
        expected,
        rtol=0,
        atol=2e-20,
    )
    np.testing.assert_array_equal(result.coefficients.cosine[:2], [1, 0])
    np.testing.assert_array_equal(result.coefficients.sine[:2], [0, 0])
    assert result.gm == model.gm and result.radius == model.radius
    assert result.frame == model.frame and result.tide_system == model.tide_system
    assert result.source.sha256 == model.source.sha256
    assert not result.errors


def test_exact_coverage_end_is_allowed_but_uncovered_tail_is_not():
    model = _field()
    # On the full new window the elapsed endpoints are -1 and +2
    # days, so the mean trend factor is +0.5 / 365.25.
    year = Fraction(1461, 4)
    factor = Fraction(1, 2) / year
    expected = [float((-3 - 7 * factor) / 10**6), float((6 + 11 * factor) / 10**6)]
    result = model.mean(JOIN, COVERAGE_END, convention=CONVENTION)
    np.testing.assert_allclose(
        [result.coefficients.cosine[2], result.coefficients.sine[2]],
        expected,
        rtol=0,
        atol=2e-20,
    )
    # A single uncovered microsecond is still incomplete coverage.
    with pytest.raises(ValueError, match="coverage"):
        model.mean(
            START,
            COVERAGE_END + timedelta(microseconds=1),
            convention=CONVENTION,
        )
