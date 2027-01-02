import numpy as np
import pytest
from thegeodesy import u

from pygeoid.models._basin_intersection import _basin_intersection

AREA = u.m**2


def solve(joint, **options):
    inputs = dict(
        areas=np.array([4, 8, 16, 32]) * AREA,
        left_fractions=[0.75, 0.5, 0.25, 0],
        right_fractions=[0.5, 0.25, 0.75, 0.5],
        joint_fractions=joint,
        cell_ids=("west", "seam", "east", "out"),
        left_missing=[False, True, False, False],
        right_missing=[False, False, True, False],
    )
    return _basin_intersection(**(inputs | options))


def test_independent_basin_denominators_and_joint_area():
    masks = np.array([False, True, False, False])
    joint = [0.25, 0.125, 0.125, 0]
    out = solve(joint, left_missing=masks)
    # Independent cell areas × fractions. Left total 3+4+4=11;
    # right 2+2+12+16=32; joint 1+1+2=4; only west represented jointly.
    assert out.cell_ids == ("west", "seam", "east", "out")
    assert out.left_total == 11 * AREA and out.right_total == 32 * AREA
    assert out.joint_total == 4 * AREA and out.common_represented == 1 * AREA
    assert out.left_coverage == 1 / 11 and out.right_coverage == 1 / 32
    assert out.joint_coverage == 1 / 4
    # Individually represented areas need not equal common intersection.
    assert out.left_represented == 7 * AREA and out.right_represented == 20 * AREA
    assert (
        out.left_individual_coverage == 7 / 11
        and out.right_individual_coverage == 20 / 32
    )
    assert out.left_missing == (False, True, False, False)
    assert out.right_missing == (False, False, True, False)
    assert out.common_missing == (False, True, True, False)
    np.testing.assert_array_equal(out.areas.m_as(AREA), [4, 8, 16, 32])
    masks[:] = True
    joint[0] = 0
    assert out.fractions[2][0] == 0.25 and not out.left_missing[0]
    # Same marginal fractions allow another explicitly supplied overlap.
    # Neither min(left,right) nor product of marginals determines it.
    changed = solve([0.5, 0, 0, 0])
    assert changed.common_represented == 2 * AREA
    assert changed.left_coverage == 2 / 11 and changed.right_coverage == 2 / 32
    assert changed.joint_total == 2 * AREA
    cm = solve(
        [0.25, 0.125, 0.125, 0],
        areas=np.array([40000, 80000, 160000, 320000]) * u.cm**2,
    )
    assert cm.common_represented.m_as(AREA) == pytest.approx(1, rel=0, abs=2e-15)


def test_empty_overlap_zero_denominator_and_missing_are_distinct():
    out = solve(
        [0, 0, 0, 0],
        left_fractions=[0.25, 0.5, 0, 0],
        right_fractions=[0.5, 0.25, 0.75, 0.5],
    )
    assert out.joint_total == 0 * AREA and out.common_represented == 0 * AREA
    assert out.left_coverage == out.right_coverage == 0 and out.joint_coverage is None
    empty = solve([0, 0, 0, 0], left_fractions=[0] * 4)
    assert empty.left_total == 0 * AREA and empty.left_coverage is None
    assert empty.left_individual_coverage is None and empty.right_coverage == 0
    missing = solve([0.25, 0.125, 0.125, 0], left_missing=[True] * 4)
    assert missing.joint_total == 4 * AREA and missing.common_represented == 0 * AREA
    assert (
        missing.left_coverage == missing.right_coverage == missing.joint_coverage == 0
    )


def test_invalid_intersection_bounds_and_registration():
    # West lower bound .75+.5-1=.25; upper min=.5. East upper .25.
    for joint in (
        None,
        [np.nextafter(0.25, 0), 0.125, 0.125, 0],
        [np.nextafter(0.5, 1), 0, 0, 0],
        [0.25, 0.125, 0.5, 0],
        [0.25, 0.125, 0.125, 0.1],
        [0.25, np.nan, 0.125, 0],
        np.ma.array([0.25, 0.125, 0.125, 0], mask=False),
        [0.25, 0.125, 0.125, 0] * u.dimensionless,
    ):
        with pytest.raises((ValueError, TypeError)):
            solve(joint)
    for options in (
        dict(cell_ids=("west", "seam", "seam", "out")),
        dict(areas=[4, 8, 16, 32] * u.m),
        dict(areas=[4, 8, -16, 32] * AREA),
        dict(left_fractions=[0.75, 0.5, 1.2, 0]),
        dict(right_missing=[0, 0, 1, 0]),
        dict(left_missing=np.ma.array([False] * 4, mask=False)),
        dict(left_missing=[False, True]),
    ):
        with pytest.raises((ValueError, TypeError)):
            solve([0.25, 0.125, 0.125, 0], **options)
    with pytest.raises(TypeError):
        _basin_intersection(
            [1] * AREA,
            [0.5],
            [0.5],
            cell_ids=("a",),
            left_missing=[False],
            right_missing=[False],
        )
