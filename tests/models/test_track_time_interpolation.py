import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.referencing import Epoch, Interval

from pygeoid.models._track_time_interpolation import _track_time_interpolation

ORIGIN = Epoch(2451545, scale="tt")
DAY = 86400_000_000_000
IDS = (
    "first",
    "one-third",
    "centre",
    "gap",
    "last",
    "masked",
    "leap-span",
    "gap-centre",
)


def day(n):
    return ORIGIN + Interval(n * DAY)


def fixture():
    # Declared centres separated by 31,29,31,30,31 days, explicitly
    # retaining a gap in April. All centres are artificial relative TT dates.
    centres = [0, 31, 60, 91, 121, 152]
    fields = []
    for month, date in enumerate(centres, 1):
        values = np.full(len(IDS), float(date))
        mask = [False] * len(IDS)
        if month == 2:
            mask[5] = True
            mask[0] = True  # Exact January centre must ignore next mask.
        fields.append(
            (
                (2020, month),
                day(date),
                IDS,
                None if month == 4 else values * u.m,
                None if month == 4 else mask,
            )
        )
    queries = tuple(zip(IDS, map(day, [0, 10, 31, 80, 152, 10, 45, 91]), strict=True))
    return fields, queries


def test_exact_centres_unequal_intervals_and_gaps():
    rows, queries = fixture()
    r = _track_time_interpolation(rows, queries, unit=u.m)
    assert r.ids == IDS
    assert r.epochs == tuple(t for _, t in queries)
    # Fields are the affine elapsed-day function on every sampled point.
    np.testing.assert_allclose(
        r.values.m_as(u.m),
        [0, 10, 31, np.nan, 152, np.nan, 45, np.nan],
        atol=4e-14,
        rtol=0,
    )
    np.testing.assert_array_equal(
        r.mask, [False, False, False, True, False, True, False, True]
    )
    assert r.reasons == (None, None, None, "gap", None, "masked endpoint", None, "gap")
    assert r.brackets[2] == ((2020, 2), (2020, 2))
    assert r.weights[2] == (1, 0)
    assert r.brackets[1] == ((2020, 1), (2020, 2))
    assert r.weights[1] == (21 / 31, 10 / 31)
    assert r.weights[6] == (15 / 29, 14 / 29)
    assert r.brackets[3] == ((2020, 3), (2020, 4))
    assert not r.mask.flags.writeable


def test_reject_extrapolation_skipped_month_and_changed_labels():
    rows, q = fixture()
    for t in (day(-1), day(153)):
        with pytest.raises(ValueError, match="Extrapolation"):
            _track_time_interpolation(rows, ((IDS[0], t), *q[1:]), unit=u.m)
    with pytest.raises(ValueError, match="consecutive"):
        _track_time_interpolation(rows[:3] + rows[4:], q, unit=u.m)
    with pytest.raises(ValueError, match="track IDs"):
        _track_time_interpolation(
            [rows[0], rows[1][:2] + (IDS[::-1],) + rows[1][3:], *rows[2:]], q, unit=u.m
        )
    with pytest.raises(ValueError, match="scales"):
        _track_time_interpolation(
            rows, ((IDS[0], Epoch(2451545, scale="tai")), *q[1:]), unit=u.m
        )
    with pytest.raises(ValueError, match="Gap"):
        _track_time_interpolation(
            [*rows[:3], rows[3][:4] + ([False] * len(IDS),), *rows[4:]], q, unit=u.m
        )


def test_single_centre_exact_and_unit_conversion():
    row = ((2020, 1), day(0), ("p",), [200] * u.cm, [False])
    r = _track_time_interpolation(iter([row]), [("p", day(0))], unit=u.m)
    assert r.values.m_as(u.m).tolist() == [2]
    with pytest.raises(ValueError, match="Extrapolation"):
        _track_time_interpolation([row], [("p", day(1))], unit=u.m)
