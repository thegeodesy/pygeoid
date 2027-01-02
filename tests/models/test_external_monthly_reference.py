"""Synthetic supplied-reference coefficient differences and dated evidence."""

from dataclasses import replace

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch, Interval

from pygeoid.models import GravityModel, ModelSource, MonthlyGravitySeries
from pygeoid.models._external_monthly_reference import _external_monthly_reference

GM = u.m**3 / u.s**2
ORIGIN = Epoch(2451545, scale="tt")
DAY = 86400_000_000_000


def day(n):
    return ORIGIN + Interval(n * DAY)


def field(name, cosine, sine, *, errors=None):
    return GravityModel(
        name=name,
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4 * GM,
        radius=2 * u.m,
        coefficients=Harmonics(cosine, sine),
        errors={} if errors is None else errors,
        source=ModelSource(name, name[0] * 64, notes=("Synthetic supplied field",)),
    )


def build(rows, **changes):
    options = dict(
        centre="C",
        release="R",
        first=(2024, 12),
        last=(2025, 3),
        min_degree=1,
        max_degree=1,
        complete=True,
    )
    return MonthlyGravitySeries.from_models(rows, **(options | changes))


@pytest.fixture
def supplied():
    # Degree two is intentionally retained in the original static file,
    # but the monthly series explicitly requests degree one only.
    reference = field(
        "a",
        [10, 2, -3, 99, 8, 7],
        [0, 0, 4, 0, 1, 2],
        errors={"calibrated": Harmonics([1, 2, 3, 4, 5, 6], [0, 0, 4, 0, 5, 6])},
    )
    first = field(
        "b",
        [1, 5, -3, 7, 8, 9],
        [0, 0, 8, 0, 1, 2],
        errors={"formal": Harmonics([1, 2, 3, 4, 5, 6], [0, 0, 7, 0, 8, 9])},
    )
    last = field(
        "c",
        [7, -1, 1, 1, 2, 3],
        [0, 0, 0, 0, 1, 2],
        errors={"formal": Harmonics([2, 3, 4, 5, 6, 7], [0, 0, 8, 0, 9, 10])},
    )
    rows = [
        ((2025, 3), (day(65), day(99)), day(70), last),
        ((2025, 1), (day(30), day(56)), None, None),
        ((2024, 12), (day(4), day(30)), day(4), first),
    ]
    return build(rows), reference, first, last


def test_supplied_baseline_not_sample_mean_and_gap_provenance(supplied):
    series, reference, first, last = supplied
    result = _external_monthly_reference(series, reference, reference_complete=True)
    assert result.series is series
    assert result.reference is reference
    assert result.series.centre == "C" and result.series.release == "R"
    assert result.selected_reference.source is reference.source
    assert (
        result.selected_reference.first_degree,
        result.selected_reference.degree,
    ) == (1, 1)
    assert result.selected_reference.coefficients.cosine.tolist() == [0, 2, -3]
    assert result.selected_reference.coefficients.sine.tolist() == [0, 0, 4]
    assert [(row.month, row.coverage, row.effective_epoch) for row in result.rows] == [
        ((2024, 12), (day(4), day(30)), day(4)),
        ((2025, 1), (day(30), day(56)), None),
        ((2025, 2), None, None),
        ((2025, 3), (day(65), day(99)), day(70)),
    ]
    assert series.missing_months == ((2025, 1), (2025, 2))
    for i in (1, 2):
        assert result.rows[i].monthly_solution is result.rows[i].comparison is None

    # Independent direct degree-1 table: month C/S minus the supplied
    # (2, -3, 4) reference. All values are exact binary64 integers.
    expected = [
        ([0, 3, 0], [0, 0, 4]),
        ([0, -3, 4], [0, 0, -4]),
    ]
    for index, source, (c, s) in zip((0, 3), (first, last), expected, strict=True):
        row = result.rows[index]
        comparison = row.comparison
        assert row.monthly_solution is series.months[index].model is comparison.monthly
        assert comparison.monthly.source is source.source
        assert comparison.reference is result.selected_reference
        assert comparison.reference.source is reference.source
        assert comparison.monthly.errors.keys() == {"formal"}
        assert comparison.reference.errors.keys() == {"calibrated"}
        np.testing.assert_array_equal(
            comparison.monthly.errors["formal"].cosine,
            [0, *source.errors["formal"].cosine[1:3]],
        )
        np.testing.assert_array_equal(
            comparison.reference.errors["calibrated"].cosine, [0, 2, 3]
        )
        residual = comparison.residual
        assert residual.source is None and residual.errors == {}
        assert (residual.first_degree, residual.degree) == (1, 1)
        assert residual.gm == 4 * GM and residual.radius == 2 * u.m
        assert residual.frame == "F" and residual.tide_system == "zero-tide"
        np.testing.assert_array_equal(residual.coefficients.cosine, c)
        np.testing.assert_array_equal(residual.coefficients.sine, s)
    # Residual sums are not generally zero, as would be true after
    # replacing the supplied reference by the sample mean.
    assert (
        sum(result.rows[i].comparison.residual.coefficients.cosine[2] for i in (0, 3))
        == 4
    )
    assert reference.coefficients.cosine.tolist() == [10, 2, -3, 99, 8, 7]
    assert first.coefficients.cosine.tolist() == [1, 5, -3, 7, 8, 9]


def test_exact_band_and_single_month_not_zeroed():
    reference = field("a", [2], [0])
    monthly = field("b", [5], [0])
    series = build(
        [((2025, 1), (day(0), day(2)), day(0), monthly)],
        first=(2025, 1),
        last=(2025, 1),
        min_degree=0,
        max_degree=0,
    )
    result = _external_monthly_reference(series, reference, reference_complete=True)
    assert result.selected_reference is reference
    assert result.rows[0].comparison.residual.coefficients.cosine.tolist() == [3]
    # An observed equal coefficient remains a declared zero residual,
    # not a missing row or an unavailable degree.
    equal = _external_monthly_reference(series, monthly, reference_complete=True)
    assert equal.rows[0].comparison.residual.coefficients.cosine.tolist() == [0]
    assert equal.rows[0].comparison is not None


@pytest.mark.parametrize(
    "changes",
    [
        dict(tide_system="mean-tide"),
        dict(tide_system=None),
        dict(frame="other"),
        dict(frame=None),
        dict(body="Moon"),
        dict(gm=4.1 * GM),
        dict(radius=3 * u.m),
        dict(source=ModelSource("bad", "f" * 64, notes=("Omitted degree support",))),
    ],
)
def test_incompatible_reference_metadata(supplied, changes):
    series, reference, _, _ = supplied
    with pytest.raises(ValueError):
        _external_monthly_reference(
            series, replace(reference, **changes), reference_complete=True
        )


def test_insufficient_band_and_explicit_complete_policy(supplied):
    series, reference, _, _ = supplied
    for wrong in (
        reference.select(max_degree=0),
        reference.select(min_degree=2),
    ):
        with pytest.raises(ValueError, match="band"):
            _external_monthly_reference(series, wrong, reference_complete=True)
    for complete in (False, 1, None):
        with pytest.raises(ValueError, match="complete"):
            _external_monthly_reference(series, reference, reference_complete=complete)
    with pytest.raises(TypeError):
        _external_monthly_reference(series, None, reference_complete=True)


def test_all_gap_series_preserves_reference_and_validates_it(supplied):
    _, reference, _, _ = supplied
    series = build([((2025, 1), (day(1), day(4)), None, None)])
    result = _external_monthly_reference(series, reference, reference_complete=True)
    assert result.reference is reference
    assert all(row.comparison is None for row in result.rows)
    assert result.rows[1].coverage == (day(1), day(4))
    assert len(result.rows) == 4
    for invalid in (replace(reference, frame=None), reference.select(min_degree=2)):
        with pytest.raises(ValueError):
            _external_monthly_reference(series, invalid, reference_complete=True)


def test_nonfinite_residual_is_not_published():
    maximum = np.finfo(float).max
    monthly = field("b", [maximum], [0])
    reference = field("a", [-maximum], [0])
    series = build(
        [((2025, 1), (day(0), day(1)), day(0), monthly)],
        first=(2025, 1),
        last=(2025, 1),
        min_degree=0,
        max_degree=0,
    )
    with pytest.raises(ValueError, match="Unrepresentable coefficient residual"):
        _external_monthly_reference(series, reference, reference_complete=True)
