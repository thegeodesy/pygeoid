from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
from thegeodesy import u

from pygeoid.models._map_alignment import _align_monthly_maps, _MonthlyMap


def _kwargs(registration="node"):
    return dict(
        releases=("old", "new"),
        bodies=("Earth", "Earth"),
        frames=("F", "F"),
        height_references=("ellipsoidal", "ellipsoidal"),
        registrations=(registration, registration),
        unit=u.m,
    )


def test_reversed_axes_seam_masks_and_month_ledger():
    old = _MonthlyMap(
        (2020, 1),
        np.array([10, -10]) * u.deg,
        np.array([-180, 0, 180]) * u.deg,
        10 * u.m,
        np.array([[1, 2, 1], [3, 4, 3]]) * u.m,
        np.array([[False, False, False], [False, True, False]]),
    )
    new = _MonthlyMap(
        (2020, 1),
        np.array([-10, 10]) * u.deg,
        np.array([180, 0]) * u.deg,
        np.ones((2, 2)) * 1000 * u.cm,
        np.array([[300, 400], [100, 200]]) * u.cm,
        np.array([[False, False], [False, False]]),
    )
    gap = replace(old, month=(2020, 2), values=None, missing=None)
    later = replace(new, month=(2020, 3))
    aligned = _align_monthly_maps([old, gap], [later, new], **_kwargs())
    assert len(aligned.keys) == 12
    assert aligned.releases == ("old", "new")
    assert [k.month for k in aligned.keys] == [(2020, 1)] * 4 + [(2020, 2)] * 4 + [
        (2020, 3)
    ] * 4
    assert [(k.latitude_deg, k.longitude_deg) for k in aligned.keys[:4]] == [
        (10, 180),
        (10, 0),
        (-10, 180),
        (-10, 0),
    ]
    # Hand-enumerated physical matches, not a reshape of either map.
    np.testing.assert_array_equal(aligned.left.m_as(u.m)[:4], [1, 2, 3, np.nan])
    np.testing.assert_array_equal(aligned.right.m_as(u.m)[:4], [1, 2, 3, 4])
    assert (
        aligned.left_status
        == ("available",) * 3 + ("masked",) + ("gap",) * 4 + ("absent",) * 4
    )
    assert (
        aligned.right_status
        == ("available",) * 4 + ("absent",) * 4 + ("available",) * 4
    )
    assert aligned.left_indices[0] == ((0, 0), (0, 2))
    assert aligned.right_indices[0] == ((1, 0),)
    assert aligned.right_indices[4] == ()
    assert np.isnan(aligned.left.m_as(u.m)[4:]).all()
    assert np.isnan(aligned.right.m_as(u.m)[4:8]).all()


def test_decimal_alias_height_and_pole_identity():
    old = _MonthlyMap(
        (2020, 1),
        np.array([0, 90]) * u.deg,
        np.array([0.1, 360.1]) * u.deg,
        0 * u.m,
        np.array([[1, 1], [2, 2]]) * u.m,
        np.zeros((2, 2), bool),
    )
    new = replace(
        old,
        longitude=np.array([0.1]) * u.deg,
        values=np.array([[1], [2]]) * u.m,
        missing=np.zeros((2, 1), bool),
    )
    aligned = _align_monthly_maps([old], [new], **_kwargs())
    assert len(aligned.keys) == 2
    assert aligned.keys[0].longitude_deg == Fraction(1, 10)
    assert aligned.keys[1].longitude_deg == 0
    assert aligned.left_indices == (((0, 0), (0, 1)), ((1, 0), (1, 1)))
    raised = _align_monthly_maps([old], [replace(new, height=1 * u.m)], **_kwargs())
    assert len(raised.keys) == 4 and raised.right_status[:2] == ("absent",) * 2
    shifted = replace(new, longitude=np.array([np.nextafter(0.1, 1.0)]) * u.deg)
    assert len(_align_monthly_maps([old], [shifted], **_kwargs()).keys) == 3
    for bad in (
        replace(old, values=np.array([[1, 2], [2, 2]]) * u.m),
        replace(old, missing=np.array([[False, True], [False, False]])),
        replace(old, values=np.array([[1, 1], [2, 3]]) * u.m),
    ):
        with pytest.raises(ValueError, match="Conflicting duplicate"):
            _align_monthly_maps([bad], [new], **_kwargs())


def test_cell_bounds_are_part_of_identity():
    old = _MonthlyMap(
        (2020, 1),
        np.array([0]) * u.deg,
        np.array([0]) * u.deg,
        0 * u.m,
        np.array([[5]]) * u.m,
        np.zeros((1, 1), bool),
        np.array([[-5, 5]]) * u.deg,
        np.array([[350, 10]]) * u.deg,
    )
    new = replace(
        old,
        longitude=np.array([360]) * u.deg,
        longitude_bounds=np.array([[-10, 10]]) * u.deg,
    )
    kw = _kwargs("cell")
    joined = _align_monthly_maps([old], [new], **kw)
    assert len(joined.keys) == 1 and joined.keys[0].longitude_arc_deg == (350, 20)
    different = replace(new, latitude_bounds=np.array([[-4, 4]]) * u.deg)
    unjoined = _align_monthly_maps([old], [different], **kw)
    assert len(unjoined.keys) == 2
    assert unjoined.left_status == ("available", "absent")
    assert unjoined.right_status == ("absent", "available")
    with pytest.raises(ValueError):
        _align_monthly_maps(
            [old], [replace(new, longitude_bounds=np.array([[20, 30]]) * u.deg)], **kw
        )
    with pytest.raises(ValueError):
        _align_monthly_maps([old], [new], **(kw | {"registrations": ("cell", "node")}))
    with pytest.raises(ValueError):
        _align_monthly_maps([old], [new], **(kw | {"bodies": ("Mars", "Earth")}))
    with pytest.raises(ValueError):
        _align_monthly_maps([old, old], [new], **kw)
