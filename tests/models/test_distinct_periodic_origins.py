"""Two distinct frequencies which coincide in phase at one civil epoch."""

from datetime import datetime, timedelta
from math import pi, sqrt

import numpy as np
import pytest
from thegeodesy import u

from pygeoid.models import GlobalGravityModel, ModelSource, TemporalGravityModel

CONVENTION = "gregorian-julian-year"
YEAR = timedelta(days=365, hours=6)
START = datetime(2024, 2, 29, 12)
END = START + 3 * YEAR / 4
ORIGIN_A = START - YEAR / 4
ORIGIN_B = START - YEAR / 2
BASE = (0.5e-6, -0.25e-6)
AMP_A = (2e-6, -1e-6)
AMP_B = (-3e-6, 4e-6)
# Independent phase values involve only small multiples of pi, so a few
# dozen floating-point operations have errors of order several eps.
# Both coefficient channels are O(1e-6), with opposite signed terms.
FACTOR_ATOL = 4e-15
COEFFICIENT_ATOL = 4e-20


def _model(period_b=2):
    terms = (
        ("one-year", ("sine", AMP_A, ORIGIN_A, 1)),
        ("two-year", ("sine", AMP_B, ORIGIN_B, period_b)),
    )
    return TemporalGravityModel(
        degree=1,
        entries=(
            ((None, None, ("monopole", (1, 0)), ()),),
            ((None, None, ("zonal-zero", (0, 0)), ()),),
            ((START, END, ("base", BASE), terms),),
        ),
        convention=CONVENTION,
        name="synthetic",
        body="Earth",
        frame="declared-frame",
        tide_system="zero-tide",
        gm=4e14 * u.m**3 / u.s**2,
        radius=6e6 * u.m,
        source=ModelSource("synthetic", "4" * 64),
    )


def _check(result, expected_factors, field):
    assert isinstance(result.model, GlobalGravityModel)
    assert result.static_support == (0, 1)
    assert result.variable_support == (2,)
    assert result.responses[:2] == ((("monopole", 1),), (("zonal-zero", 1),))
    assert tuple(label for label, _ in result.responses[2]) == (
        "base",
        "one-year",
        "two-year",
    )
    np.testing.assert_allclose(
        [weight for _, weight in result.responses[2]],
        [1, *expected_factors],
        rtol=0,
        atol=FACTOR_ATOL,
    )
    # Independent signed C and S amplitudes; factors are dimensionless.
    a, b = expected_factors
    expected = np.array(BASE) + a * np.array(AMP_A) + b * np.array(AMP_B)
    np.testing.assert_allclose(
        [result.model.coefficients.cosine[2], result.model.coefficients.sine[2]],
        expected,
        rtol=0,
        atol=COEFFICIENT_ATOL,
    )
    np.testing.assert_array_equal(result.model.coefficients.cosine[:2], [1, 0])
    np.testing.assert_array_equal(result.model.coefficients.sine[:2], [0, 0])
    assert result.model.gm == field.gm and result.model.radius == field.radius
    assert result.model.frame == field.frame
    assert result.model.tide_system == field.tide_system
    assert result.model.source.sha256 == field.source.sha256
    assert not result.model.errors


@pytest.mark.parametrize(
    "offset,expected",
    [
        (timedelta(0), (1, 1)),
        (YEAR / 4, (0, sqrt(2) / 2)),
        (YEAR / 2, (-1, 0)),
    ],
)
def test_coincidence_and_displaced_epochs(offset, expected):
    # t=0 is a quarter-cycle after each term's own origin, despite
    # the different periods. At t=1/4, phases are pi and 3pi/4;
    # at t=1/2, phases are 3pi/2 and pi.
    field = _model()
    epoch = START + offset
    result = field.at_epoch_with_responses(epoch, convention=CONVENTION)
    assert result.epoch == epoch and result.convention == CONVENTION
    _check(result, expected, field)
    nominal = field.at_epoch(epoch, convention=CONVENTION)
    np.testing.assert_array_equal(
        nominal.coefficients.cosine, result.model.coefficients.cosine
    )
    np.testing.assert_array_equal(
        nominal.coefficients.sine, result.model.coefficients.sine
    )


@pytest.mark.parametrize(
    "end,expected",
    [
        (START + YEAR / 4, (2 / pi, 2 * sqrt(2) / pi)),
        (END, (-2 / (3 * pi), 2 * sqrt(2) / (3 * pi))),
    ],
)
def test_interval_average_by_analytic_integration(end, expected):
    # With t measured from START in Julian years, the two factors are
    # sin(2*pi*t + pi/2) and sin(pi*t + pi/2).
    # Their interval means integrate to
    # [cos(pi/2)-cos(k*d+pi/2)]/(k*d), k=2*pi or pi,
    # for duration d=1/4 or 3/4. Use the closed-form values above,
    # not midpoint sampling, numerical quadrature or library factors.
    field = _model()
    result = field.mean_with_responses(START, end, convention=CONVENTION)
    _check(result, expected, field)
    assert result.interval == (START, end)
    assert result.boundaries == (START, end)
    assert result.convention == CONVENTION
    base, a, b = result.terms[2]
    assert base.identity == "base"
    assert (a.identity, a.origin, a.period) == ("one-year", ORIGIN_A, 1)
    assert (b.identity, b.origin, b.period) == ("two-year", ORIGIN_B, 2)
    for term in (base, a, b):
        assert term.window == (START, END)
        assert term.active_window == (START, end)
    nominal = field.mean(START, end, convention=CONVENTION)
    np.testing.assert_array_equal(
        nominal.coefficients.cosine, result.model.coefficients.cosine
    )
    np.testing.assert_array_equal(
        nominal.coefficients.sine, result.model.coefficients.sine
    )


def test_half_open_boundary_and_invalid_period_or_convention():
    field = _model()
    # START was an included boundary in the coincident-phase control;
    # END is a valid interval boundary but not a sampling epoch.
    with pytest.raises(ValueError, match="window"):
        field.at_epoch(END, convention=CONVENTION)
    with pytest.raises(ValueError, match="coverage"):
        field.mean(START, END + timedelta(microseconds=1), convention=CONVENTION)
    with pytest.raises(ValueError, match="convention"):
        field.at_epoch(START, convention="decimal-year")
    with pytest.raises(ValueError, match="positive period"):
        _model(period_b=0)
