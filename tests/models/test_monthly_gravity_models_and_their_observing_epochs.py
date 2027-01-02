from dataclasses import replace
from math import cos, pi, sin

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch, Interval

from pygeoid.models import (
    GravityModel,
    ModelSource,
    MonthlyGravitySeries,
    TemporalGravityModel,
)

DAY = 86400_000_000_000
ORIGIN = Epoch(2451545, scale="tt")


def day(n):
    return ORIGIN + Interval(n * DAY)


def build(rows, **options):
    kw = dict(
        centre="C",
        release="R",
        first=(2024, 12),
        last=(2025, 2),
        min_degree=0,
        max_degree=0,
        complete=True,
    )
    return MonthlyGravitySeries.from_models(rows, **(kw | options))


@pytest.fixture
def monthly():
    model = GravityModel(
        name="Monthly",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics([1], [0]),
        errors={"formal": Harmonics([0.1], [0])},
        source=ModelSource("month", "a" * 64),
    )
    return model


def test_solution_epoch_not_midpoint(monthly):
    # Analytic cosine term on declared 360-day model year. The supplied
    # monthly mean is not assumed to equal any instantaneous snapshot.
    temporal = TemporalGravityModel(
        degree=0,
        entries=[((0, 1, ("base", [1, 0]), (("cycle", ("cosine", [0.2, 0], 0, 1)),)),)],
        convention="model-years",
        name="temporal",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=monthly.gm,
        radius=monthly.radius,
        source=ModelSource("interval", "b" * 64),
    )
    means = []
    rows = []
    for month, lo, hi, effective in (
        ((2024, 12), 15, 45, 26),
        ((2025, 2), 75, 105, 80),
    ):
        a, b = lo / 360, hi / 360
        expected = 1 + 0.2 * (sin(2 * pi * b) - sin(2 * pi * a)) / (2 * pi * (b - a))
        means.append(expected)
        rows.append(
            (
                month,
                (day(lo), day(hi)),
                day(effective),
                replace(monthly, coefficients=Harmonics([expected], [0])),
            )
        )
    series = build(reversed(rows))
    assert series.centre == "C" and series.release == "R"
    assert tuple(r.month for r in series.months) == ((2024, 12), (2025, 1), (2025, 2))
    assert series.missing_months == ((2025, 1),)
    for row, expected, mid in zip(
        (series.at_month((2024, 12)), series.at_month((2025, 2))),
        means,
        (30, 90),
        strict=True,
    ):
        original = rows[0 if mid == 30 else 1]
        assert row.coverage == original[1] and row.effective_epoch == original[2]
        assert row.effective_epoch != day(mid)
        model = row.model
        assert model.source is monthly.source
        assert model.gm.m_as(u.m**3 / u.s**2) == 4 and model.radius.m_as(u.m) == 2
        assert model.errors["formal"].cosine[0] == 0.1
        assert model.coefficients.cosine[0] == expected
        snapshot = temporal.at_epoch(mid / 360, convention="model-years")
        assert snapshot.coefficients.cosine[0] == pytest.approx(
            1 + 0.2 * cos(2 * pi * mid / 360), abs=3e-16, rel=0
        )
        if mid == 30:
            assert (
                abs(model.coefficients.cosine[0] - snapshot.coefficients.cosine[0])
                > 1e-3
            )
    gap = series.at_month((2025, 1))
    assert gap.model is gap.effective_epoch is gap.coverage is None
    with pytest.raises(KeyError):
        series.at_month((2025, 3))
    with pytest.raises(ValueError):
        series.at_month((2025, 1.5))
    with pytest.raises(TypeError):
        series + build([], release="other")


def test_selection_and_invalid_series(monthly):
    m = replace(
        monthly,
        coefficients=Harmonics([1, 2, 3], [0, 0, 4]),
        errors={"formal": Harmonics([0.1, 0.2, 0.3], [0, 0, 0.4])},
    )
    rows = [
        ((2024, 12), (day(0), day(30)), day(4), m),
        ((2025, 1), (day(30), day(50)), None, None),
    ]
    out = build(rows, min_degree=1, max_degree=1)
    selected = out.at_month((2024, 12)).model
    assert selected.first_degree == selected.degree == 1
    np.testing.assert_array_equal(selected.coefficients.cosine, [0, 2, 3])
    np.testing.assert_array_equal(selected.errors["formal"].cosine, [0, 0.2, 0.3])
    assert m.coefficients.cosine[0] == 1
    assert out.at_month((2025, 1)).coverage == rows[1][1]
    assert out.at_month((2025, 1)).model is None
    bad = [
        rows + rows,
        [((2024, 12), (day(0), day(30)), day(30), m)],
        [((2024, 12), (day(15), day(0)), day(0), m)],
        [((2024, 12), (day(0), day(30)), None, m)],
        [((2024, 12), (day(0), day(30)), day(4), None)],
        [((2024, 12), (day(0), day(30)), day(4).to_scale("tai"), m)],
        rows + [((2025, 2), (day(50), day(80)), day(60), replace(m, frame="G"))],
    ]
    for values in bad:
        with pytest.raises(ValueError):
            build(values, min_degree=1, max_degree=1)
    with pytest.raises(ValueError):
        build(rows, complete=False)
