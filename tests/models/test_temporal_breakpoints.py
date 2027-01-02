"""Independent synthetic membership arcs on explicit time conventions."""

from datetime import UTC, datetime, timedelta
from math import nextafter

import pytest
from thegeodesy import u

from pygeoid.models import ModelSource, TemporalGravityModel
from pygeoid.models._temporal_breakpoints import _temporal_breakpoints


def model(entries, *, degree=0, convention="model-years"):
    return TemporalGravityModel(
        degree=degree,
        entries=entries,
        convention=convention,
        name="Synthetic",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4e14 * u.m**3 / u.s**2,
        radius=6e6 * u.m,
        source=ModelSource("synthetic", "0" * 64),
    )


def base(start, end, label="base", terms=()):
    return start, end, (label, (0, 0)), terms


def membership(arc):
    return tuple((t.coefficient, t.window_index, t.identity) for t in arc.terms)


def test_interleaved_mixed_boundaries_and_gaps():
    # Independent hand timeline. Coefficient 0 is static, coefficient 1
    # has touching windows with repeated textual labels, and coefficient
    # 2 changes coverage at unrelated cuts. Index 1's source windows
    # deliberately arrive in reverse chronological order.
    field = model(
        (
            (base(None, None, "same"),),
            (
                base(2, 4, "same", (("trend", ("linear", (1, 0), 2, None)),)),
                base(0, 2, "same", (("trend", ("linear", (0, 0), -1, None)),)),
            ),
            (
                base(1, 3, "same", (("cycle", ("cosine", (0, 0), 1, 2)),)),
                base(5, 6, "other", (("cycle", ("sine", (0, 4), 5, 1)),)),
            ),
        ),
        degree=1,
    )
    result = _temporal_breakpoints(field, -1, 7, convention=field.convention)
    assert result.interval == (-1, 7)
    assert result.convention == "model-years"
    static = ((0, 0, "same"),)
    left = ((1, 1, "same"), (1, 1, "trend"))
    right = ((1, 0, "same"), (1, 0, "trend"))
    middle = ((2, 0, "same"), (2, 0, "cycle"))
    late = ((2, 1, "other"), (2, 1, "cycle"))
    expected = [
        (-1, 0, static, (1, 2)),
        (0, 1, static + left, (2,)),
        (1, 2, static + left + middle, ()),
        (2, 3, static + right + middle, ()),
        (3, 4, static + right, (2,)),
        (4, 5, static, (1, 2)),
        (5, 6, static + late, (1,)),
        (6, 7, static, (1, 2)),
    ]
    assert [
        (arc.start, arc.end, membership(arc), arc.missing) for arc in result.arcs
    ] == expected
    assert [arc.complete for arc in result.arcs] == [
        False,
        False,
        True,
        True,
        False,
        False,
        False,
        False,
    ]
    # Same text labels and explicit zero amplitudes are not collapsed.
    before, after = result.arcs[2].terms[1:3]
    assert before.base and before.window == (0, 2)
    assert after.kind == "linear" and after.origin == -1 and after.period is None
    assert not after.base
    zero_cycle = result.arcs[2].terms[-1]
    assert zero_cycle.kind == "cosine" and zero_cycle.period == 2
    assert zero_cycle.window == (1, 3) and zero_cycle.origin == 1
    assert result.arcs[0].terms[0].window == (None, None)
    assert result.arcs[0].terms[0].origin is None
    for arc in result.arcs:
        if arc.complete:
            # Independent agreement with existing epoch resolution
            # evaluated at exactly the inclusive left boundary.
            selected = field.at_epoch_with_responses(
                arc.start, convention=field.convention
            )
            assert tuple(
                tuple(t.identity for t in arc.terms if t.coefficient == i)
                for i in range(3)
            ) == tuple(tuple(name for name, _ in row) for row in selected.responses)
        else:
            with pytest.raises(ValueError, match="window"):
                field.at_epoch(arc.start, convention=field.convention)


def test_touching_equal_text_windows_are_distinct_and_clipped():
    field = model(((base(0, 1), base(1, 2), base(4, 5)),))
    result = _temporal_breakpoints(field, 0.5, 1.5, convention=field.convention)
    assert [(a.start, a.end) for a in result.arcs] == [(0.5, 1), (1, 1.5)]
    assert [a.terms[0].window_index for a in result.arcs] == [0, 1]
    assert [a.terms[0].window for a in result.arcs] == [(0, 1), (1, 2)]
    assert all(a.complete for a in result.arcs)
    # Exclude terms merely touching the right/left request boundary.
    clipped = _temporal_breakpoints(field, 2, 4, convention=field.convention)
    (gap,) = clipped.arcs
    assert (gap.start, gap.end, gap.terms, gap.missing) == (2, 4, (), (0,))


def test_wholly_uncovered_and_static_only():
    field = model(((base(1, 2),),))
    (gap,) = _temporal_breakpoints(field, 3, 4, convention=field.convention).arcs
    assert gap.terms == () and gap.missing == (0,) and not gap.complete
    field = model(((base(None, None),),))
    (arc,) = _temporal_breakpoints(field, -3000, 9000, convention=field.convention).arcs
    assert arc.complete and arc.missing == ()
    assert (arc.start, arc.end) == (-3000, 9000)
    assert membership(arc) == ((0, 0, "base"),)


def test_adjacent_binary64_endpoints_do_not_erase_gap():
    a = 2024.0
    b = nextafter(a, float("inf"))
    c = nextafter(b, float("inf"))
    d = nextafter(c, float("inf"))
    field = model(((base(a, b), base(c, d)),))
    result = _temporal_breakpoints(field, a, d, convention=field.convention)
    assert [(x.start, x.end, x.missing) for x in result.arcs] == [
        (a, b, ()),
        (b, c, (0,)),
        (c, d, ()),
    ]
    assert result.arcs[1].terms == ()


def test_civil_leap_day_and_microsecond_mixed_boundaries():
    a = datetime(2024, 2, 28, 23, 59, 59, 999999)
    b = datetime(2024, 2, 29)
    c = b + timedelta(microseconds=1)
    d = datetime(2024, 3, 1)
    field = model(
        (
            (base(None, None, "static"),),
            (base(a, b), base(b, d)),
            (base(a, c), base(c, d)),
        ),
        degree=1,
        convention="gregorian-julian-year",
    )
    result = _temporal_breakpoints(field, a, d, convention=field.convention)
    assert [(x.start, x.end) for x in result.arcs] == [(a, b), (b, c), (c, d)]
    assert [tuple(t.window_index for t in x.terms) for x in result.arcs] == [
        (0, 0, 0),
        (0, 1, 0),
        (0, 1, 1),
    ]
    assert all(x.complete for x in result.arcs)
    assert result.convention == "gregorian-julian-year"


@pytest.mark.parametrize(
    "start,end",
    [
        (1, 1),
        (2, 1),
        (True, 1),
        (float("nan"), 2),
        (0, float("inf")),
        ("2000", 2001),
        (datetime(2024, 1, 1), 2025),
        (1 * u.year, 2 * u.year),
    ],
)
def test_invalid_numerical_requests(start, end):
    field = model(((base(0, 1),),))
    with pytest.raises(ValueError):
        _temporal_breakpoints(field, start, end, convention=field.convention)


def test_invalid_time_convention_and_model():
    field = model(((base(0, 1),),))
    with pytest.raises(ValueError, match="convention"):
        _temporal_breakpoints(field, 0, 1, convention="different-years")
    with pytest.raises(TypeError, match="temporal gravity model"):
        _temporal_breakpoints(None, 0, 1, convention=field.convention)
    field = model(((base(None, None),),), convention="gregorian-julian-year")
    for bad in (datetime(2024, 1, 1, tzinfo=UTC), datetime(2024, 1, 1, fold=1), 2024):
        with pytest.raises(ValueError):
            _temporal_breakpoints(
                field, bad, datetime(2024, 2, 1), convention=field.convention
            )


def test_invalid_source_windows_already_rejected():
    # The adapter uses the model's existing validation rather than
    # accepting or repairing overlapping validity declarations.
    with pytest.raises(ValueError, match="Overlapping"):
        model(((base(0, 2), base(1, 3)),))
