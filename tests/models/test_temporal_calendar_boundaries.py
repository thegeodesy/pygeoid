from datetime import UTC, date, datetime, timedelta
from math import cos, pi, sin

import numpy as np
import pytest

from pygeoid import u
from pygeoid.models import ModelSource, TemporalGravityModel


def _field(year):
    a = datetime(year, 2, 28)
    b = datetime(year, 3, 1)
    c = datetime(year, 3, 2)
    first = (
        ("trend-old", ("linear", (2, -1), a, None)),
        ("sine-old", ("sine", (3, 4), b, 1)),
    )
    second = (
        ("trend-new", ("linear", (-2, 1), a, None)),
        ("cos-new", ("cosine", (1, -2), b, 1)),
    )
    return TemporalGravityModel(
        degree=1,
        entries=(
            ((None, None, ("static0", (1, 0)), ()),),
            ((None, None, ("static1", (0, 0)), ()),),
            ((a, b, ("old", (5, 7)), first), (b, c, ("new", (11, 13)), second)),
        ),
        convention="gregorian-julian-year",
        name="synthetic",
        body="Earth",
        frame="test",
        gm=4e14 * u.m**3 / u.s**2,
        radius=6e6 * u.m,
        tide_system="zero-tide",
        source=ModelSource("synthetic", "0" * 64),
    )


@pytest.mark.parametrize("year,span", [(1900, 1), (2000, 2), (2100, 1)])
def test_civil_century_and_fractional_days(year, span):
    field = _field(year)
    convention = "gregorian-julian-year"
    a = datetime(year, 2, 28)
    b = datetime(year, 3, 1)
    # Independent Gregorian century rule, not package date conversion.
    # 12 h is exactly 1/2 civil day; 365.25 days per declared year.
    for epoch, elapsed in (
        (a, 0),
        (a + timedelta(hours=12), 0.5),
        (b - timedelta(hours=12), span - 0.5),
    ):
        r = field.at_epoch_with_responses(epoch, convention=convention)
        t = elapsed / 365.25
        s = sin(2 * pi * (elapsed - span) / 365.25)
        np.testing.assert_allclose(
            [r.model.coefficients.cosine[2], r.model.coefficients.sine[2]],
            [5 + 2 * t + 3 * s, 7 - t + 4 * s],
            rtol=0,
            atol=4e-15,
        )
        assert dict(r.responses[2]) == pytest.approx(
            {"old": 1, "trend-old": t, "sine-old": s}, abs=2e-15, rel=0
        )
    for epoch, offset in ((b, 0), (b + timedelta(hours=18), 0.75)):
        r = field.at_epoch_with_responses(epoch, convention=convention)
        t = (span + offset) / 365.25
        q = cos(2 * pi * offset / 365.25)
        np.testing.assert_allclose(
            [r.model.coefficients.cosine[2], r.model.coefficients.sine[2]],
            [11 - 2 * t + q, 13 + t - 2 * q],
            rtol=0,
            atol=4e-15,
        )
        assert dict(r.responses[2]) == pytest.approx(
            {"new": 1, "trend-new": t, "cos-new": q}, abs=2e-15, rel=0
        )
        assert r.static_support == (0, 1)
        assert r.variable_support == (2,)
    with pytest.raises(ValueError, match="window"):
        field.at_epoch(datetime(year, 3, 2), convention=convention)


@pytest.mark.parametrize(
    "bad",
    [
        date(2000, 2, 29),
        datetime(2000, 2, 29, tzinfo=UTC),
        datetime(2000, 2, 29, fold=1),
        np.datetime64("2000-02-29"),
        "2000-02-29",
        2000.15,
    ],
)
def test_civil_rejects_implicit_clock_representations(bad):
    with pytest.raises(ValueError):
        _field(2000).at_epoch(bad, convention="gregorian-julian-year")


def test_convention_cannot_be_changed_at_evaluation():
    with pytest.raises(ValueError, match="convention"):
        _field(2000).at_epoch(datetime(2000, 2, 29), convention="decimal-year")
