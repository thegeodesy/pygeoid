"""Independent calendar labels and retained observing support."""

import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch, Interval

from pygeoid.models import GravityModel, MonthlyGravitySeries
from pygeoid.models._rolling_reference_windows import _rolling_reference_windows


def series():
    model = GravityModel(
        name="synthetic",
        body="Earth",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        frame="F",
        tide_system="zero-tide",
        coefficients=Harmonics([0], [0]),
    )
    # Actual observing epochs intentionally unrelated to calendar anchors.
    epoch = Epoch(2451545, scale="tt")

    def day(n):
        return epoch + Interval(n * 86400_000_000_000)

    rows = [
        ((2024, 11), (epoch, day(1)), epoch, model),
        ((2024, 12), (day(1), day(2)), day(1), model),
        ((2025, 1), (day(2), day(3)), None, None),
        ((2025, 2), (day(3), day(4)), day(3), model),
        ((2025, 3), (day(4), day(5)), day(4), model),
    ]
    return MonthlyGravitySeries.from_models(
        rows,
        centre="C",
        release="R",
        first=(2024, 11),
        last=(2025, 3),
        min_degree=0,
        max_degree=0,
        complete=True,
    )


def rolling(s, **changes):
    return _rolling_reference_windows(
        s,
        **(
            dict(
                first=(2024, 11),
                last=(2025, 3),
                width=3,
                alignment="trailing",
                incomplete="retain",
            )
            | changes
        ),
    )


def test_rollover_missing_and_edges_are_distinct():
    s = series()
    windows = rolling(s)
    assert [w.label for w in windows] == [
        (2024, 11),
        (2024, 12),
        (2025, 1),
        (2025, 2),
        (2025, 3),
    ]
    assert [w.months for w in windows] == [
        ((2024, 9), (2024, 10), (2024, 11)),
        ((2024, 10), (2024, 11), (2024, 12)),
        ((2024, 11), (2024, 12), (2025, 1)),
        ((2024, 12), (2025, 1), (2025, 2)),
        ((2025, 1), (2025, 2), (2025, 3)),
    ]
    assert [w.outside for w in windows] == [
        ((2024, 9), (2024, 10)),
        ((2024, 10),),
        (),
        (),
        (),
    ]
    assert [w.missing for w in windows] == [
        (),
        (),
        ((2025, 1),),
        ((2025, 1),),
        ((2025, 1),),
    ]
    assert not any(w.complete for w in windows)
    assert windows[3].support == tuple(s.at_month(m) for m in windows[3].months)
    assert windows[3].support[1].coverage is not None
    assert windows[3].support[1].model is None
    assert windows[3].support[0].model.coefficients.cosine.tolist() == [0]
    assert windows[3].support[0] is s.at_month((2024, 12))


@pytest.mark.parametrize(
    "alignment,expected",
    [
        ("leading", ((2024, 12), (2025, 1), (2025, 2), (2025, 3))),
        ("trailing", ((2024, 9), (2024, 10), (2024, 11), (2024, 12))),
        ("centred-left", ((2024, 11), (2024, 12), (2025, 1), (2025, 2))),
        ("centred-right", ((2024, 10), (2024, 11), (2024, 12), (2025, 1))),
    ],
)
def test_even_width_explicit_alignment(alignment, expected):
    (row,) = rolling(
        series(), first=(2024, 12), last=(2024, 12), width=4, alignment=alignment
    )
    assert row.months == expected and (row.first, row.last) == (
        expected[0],
        expected[-1],
    )
    assert row.label == (2024, 12)


def test_incomplete_policies_and_odd_centre():
    s = series()
    retained = rolling(s, width=2)
    assert [r.label for r in retained if r.complete] == [(2024, 12), (2025, 3)]
    assert rolling(s, width=2, incomplete="skip") == tuple(
        r for r in retained if r.complete
    )
    with pytest.raises(ValueError, match="Incomplete"):
        rolling(s, width=2, incomplete="reject")
    (complete,) = rolling(
        s, width=2, first=(2024, 12), last=(2024, 12), incomplete="reject"
    )
    assert complete.complete
    kw = dict(first=(2025, 1), last=(2025, 1), width=3)
    assert rolling(s, alignment="centred-left", **kw) == rolling(
        s, alignment="centred-right", **kw
    )
    assert [r.label for r in rolling(s, width=1, incomplete="skip")] == [
        (2024, 11),
        (2024, 12),
        (2025, 2),
        (2025, 3),
    ]


@pytest.mark.parametrize(
    "changes",
    [
        {"width": 0},
        {"width": True},
        {"width": 1.5},
        {"alignment": "centred"},
        {"incomplete": "guess"},
        {"first": (2024, 10)},
        {"last": (2025, 4)},
        {"first": (2025, 2), "last": (2024, 12)},
        {"first": (2024, 13)},
    ],
)
def test_invalid(changes):
    with pytest.raises(ValueError):
        rolling(series(), **changes)


def test_calendar_limits():
    s = MonthlyGravitySeries.from_models(
        [],
        centre="C",
        release="R",
        first=(1, 1),
        last=(1, 1),
        min_degree=0,
        max_degree=0,
        complete=True,
    )
    with pytest.raises(ValueError, match="calendar"):
        rolling(s, first=(1, 1), last=(1, 1), width=2)
    (r,) = rolling(s, first=(1, 1), last=(1, 1), width=1)
    assert r.months == ((1, 1),) and r.missing == ((1, 1),)
