"""Area closure, reference support and antimeridian controls."""

from math import pi

import numpy as np
import pytest
from thegeodesy import u

from pygeoid.models._basin_coverage import _basin_coverage


def test_fixed_and_variable_denominators():
    rows = [
        ("a", [False, False, True]),
        ("b", [True, False, False]),
        ("c", [True, True, True]),
        ("gap", None),
    ]
    r = _basin_coverage(
        rows,
        [2, 6, 4] * u.m**2,
        [1, 0.5, 1],
        cell_ids=("a", "b", "c"),
        baseline_missing=[False, False, True],
    )
    assert r.total == 9 * u.m**2
    assert r.baseline == 5 * u.m**2 and r.baseline_excluded == 4 * u.m**2
    _, fixed, variable = r.rows[0]
    assert fixed.fraction == 1 and variable.fraction == 5 / 9
    assert fixed.omitted == 0 * u.m**2 and variable.omitted == 4 * u.m**2
    np.testing.assert_array_equal(fixed.weights, [0.4, 0.6, 0])
    _, fixed, variable = r.rows[1]
    assert fixed.denominator == 5 * u.m**2 and variable.denominator == 9 * u.m**2
    assert fixed.represented == 3 * u.m**2 and fixed.omitted == 2 * u.m**2
    assert variable.represented == 7 * u.m**2 and variable.omitted == 2 * u.m**2
    assert fixed.fraction == 3 / 5 and variable.fraction == 7 / 9
    assert fixed.weights is None and fixed.status == "incomplete baseline"
    np.testing.assert_allclose(variable.weights, [0, 3 / 7, 4 / 7], rtol=1e-15)
    for i, status in [(2, "zero coverage"), (3, "missing month")]:
        for record in r.rows[i][1:]:
            assert record.status == status and record.weights is None
            assert record.represented == 0 * u.m**2 and record.fraction == 0
            assert record.omitted == record.denominator


def spherical_area(lat, lon, radius):
    # Explicit unwrapped bounds, independent analytical area integral.
    south, north = np.deg2rad(lat)
    west, east = np.deg2rad(lon)
    return radius**2 * (east - west) * (np.sin(north) - np.sin(south))


def test_global_closure_and_wrapped_intersection():
    radius = 2
    # Four distinct hemispheric quadrants, one longitude sector crossing
    # +180 degrees, without duplicating a seam.
    areas = [
        spherical_area(lat, lon, radius)
        for lat in ([-90, 0], [0, 90])
        for lon in ([90, 270], [270, 450])
    ]
    r = _basin_coverage(
        [("all", [False] * 4)],
        areas * u.m**2,
        [1] * 4,
        cell_ids=range(4),
        baseline_missing=[False] * 4,
    )
    assert r.total.m_as(u.m**2) == pytest.approx(4 * pi * radius**2, rel=2e-15)
    assert r.rows[0][1].fraction == r.rows[0][2].fraction == 1
    np.testing.assert_allclose(r.rows[0][2].weights, [0.25] * 4, atol=1e-15)
    single = spherical_area([-30, 30], [170, 190], radius)
    split = sum(
        spherical_area([-30, 30], lon, radius) for lon in ([170, 180], [-180, -170])
    )
    expected = radius**2 * pi / 9
    assert single == pytest.approx(expected, rel=2e-15)
    assert split == pytest.approx(single, rel=2e-15)
    wrap = _basin_coverage(
        [("partial", [False, True])],
        [spherical_area([-30, 30], lon, radius) for lon in ([170, 180], [-180, -170])]
        * u.m**2,
        [1, 1],
        cell_ids=("west", "east"),
        baseline_missing=[False, False],
    )
    assert wrap.rows[0][2].fraction == pytest.approx(0.5, rel=2e-15)
    assert wrap.rows[0][1].weights is None


@pytest.mark.parametrize(
    "override",
    [
        {"baseline_missing": [True, True]},
        {"baseline_missing": [0, 1]},
        {"cell_ids": ["seam", "seam"]},
        {"fractions": [1, 1.1]},
        {"rows": [("a", [False, True]), ("a", None)]},
    ],
)
def test_invalid(override):
    args = dict(
        rows=[("x", None)],
        areas=[1, 2] * u.m**2,
        fractions=[1, 1],
        cell_ids=["a", "b"],
        baseline_missing=[False, False],
    )
    with pytest.raises(ValueError):
        _basin_coverage(**(args | override))


def test_tiny_omitted_area_not_lost_to_subtraction():
    r = _basin_coverage(
        [("x", [False, True])],
        [1e17, 1] * u.m**2,
        [1, 1],
        cell_ids=[1, 2],
        baseline_missing=[False, False],
    )
    assert r.rows[0][1].fraction == 1  # rounded value, not exact closure
    assert r.rows[0][1].omitted == 1 * u.m**2
    assert r.rows[0][1].weights is None
