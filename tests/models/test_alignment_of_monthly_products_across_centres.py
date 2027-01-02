from datetime import UTC, datetime

import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models import GravityModel
from pygeoid.models._monthly_alignment import _monthly_alignment


def _solution(month, start, end, *, release="R1", name="left"):
    return (
        month,
        release,
        (start, end),
        GravityModel(
            name=name,
            body="Earth",
            frame="F",
            tide_system="zero-tide",
            gm=1 * u.m**3 / u.s**2,
            radius=1 * u.m,
            coefficients=Harmonics([1, 0, 2], [0, 0, 3]),
            errors={"formal": Harmonics([0, 0, 1], [0, 0, 1])},
        ),
    )


def test_exact_month_release_and_observing_coverage():
    dec = datetime(2019, 12, 1)
    jan = datetime(2020, 1, 1)
    feb = datetime(2020, 2, 1)
    mar = datetime(2020, 3, 1)
    apr = datetime(2020, 4, 1)
    may = datetime(2020, 5, 1)
    left_dec = _solution((2019, 12), dec, jan)
    left_jan = _solution((2020, 1), jan, feb)
    left_feb = _solution((2020, 2), feb, mar)
    right_jan = _solution((2020, 1), jan, feb, name="right")
    # Same nominal month, but a different window spanning a leap month.
    right_feb = _solution((2020, 2), jan, mar, name="right")
    right_mar = _solution((2020, 3), mar, apr, name="right")
    wrong_release = _solution((2020, 4), apr, may, release="R2")
    ledger = _monthly_alignment(
        (left_feb, left_dec, left_jan, wrong_release),
        (right_mar, right_feb, right_jan),
        release="R1",
        first=(2019, 12),
        last=(2020, 4),
    )
    assert [(r.month, r.availability, r.same_coverage) for r in ledger] == [
        ((2019, 12), "left-only", None),
        ((2020, 1), "both", True),
        ((2020, 2), "both", False),
        ((2020, 3), "right-only", None),
        ((2020, 4), "neither", None),
    ]
    # Original evidence, including coefficient zeros, separate uncertainties
    # and source conventions, is returned by identity, not reconstructed.
    assert ledger[1].left.model is left_jan[-1]
    assert ledger[1].right.model is right_jan[-1]
    assert ledger[2].right.coverage == (jan, mar)
    assert all(row.release == "R1" for row in ledger)


def test_duplicate_conflict_and_distinct_release():
    a = _solution((2020, 1), datetime(2020, 1, 1), datetime(2020, 2, 1))
    b = a[:2] + ((datetime(2020, 1, 2), a[2][1]), a[-1])
    c = (a[0], "R2", a[2], a[-1])
    kwargs = dict(release="R1", first=(2020, 1), last=(2020, 1))
    for duplicate in (a, b):
        for left, right in (((a, duplicate), ()), ((), (a, duplicate))):
            with pytest.raises(ValueError, match="Duplicate or conflicting"):
                _monthly_alignment(left, right, **kwargs)
    (selected,) = _monthly_alignment((a, c), (), **kwargs)
    assert selected.left.model is a[-1]
    assert selected.right is None


@pytest.mark.parametrize(
    "month, coverage",
    [
        ((2020, 13), (datetime(2020, 1, 1), datetime(2020, 2, 1))),
        ((True, 1), (datetime(2020, 1, 1), datetime(2020, 2, 1))),
        ((2020, 1), (datetime(2020, 2, 1), datetime(2020, 1, 1))),
        ((2020, 1), (datetime(2020, 1, 1), datetime(2020, 1, 1))),
        ((2020, 1), (datetime(2020, 1, 1, tzinfo=UTC), datetime(2020, 2, 1))),
    ],
)
def test_invalid_identity_or_support(month, coverage):
    a = _solution((2020, 1), datetime(2020, 1, 1), datetime(2020, 2, 1))
    with pytest.raises(ValueError):
        _monthly_alignment(
            [(month, a[1], coverage, a[-1])],
            [],
            release="R1",
            first=(2020, 1),
            last=(2020, 1),
        )


def test_calendar_bounds():
    (row,) = _monthly_alignment([], [], release="R", first=(9999, 12), last=(9999, 12))
    assert row.month == (9999, 12)
    with pytest.raises(ValueError):
        _monthly_alignment([], [], release="R", first=(2020, 2), last=(2020, 1))
    with pytest.raises(ValueError):
        _monthly_alignment([], [], release="", first=(2020, 1), last=(2020, 1))
