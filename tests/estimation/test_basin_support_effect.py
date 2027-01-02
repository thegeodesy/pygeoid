"""Independent area-weighted change on changing and intersecting support."""

import numpy as np
import pytest
from thegeodesy import u

from pygeoid.estimation._basin_support_effect import _basin_support_effect

AREAS = [1, 2, 3] * u.m**2
FRACTIONS = [1, 0.5, 1]
OPTIONS = dict(cell_ids=("x", "y", "z"), minimum_coverage=0, unit=u.mm)


def compare(rows, **changes):
    return _basin_support_effect(rows, AREAS, FRACTIONS, **(OPTIONS | changes))


@pytest.mark.parametrize("delta", [0, 4])
def test_static_gradient_and_field_change(delta):
    rows = [
        ("before", [0, 10, np.nan] * u.mm, [False, False, True]),
        (
            "after",
            np.array([np.nan, 10 + delta, 30 + delta]) / 10 * u.cm,
            [True, False, False],
        ),
    ]
    result = compare(rows)
    assert result.months == ("before", "after")
    # Effective area weights 1,1,3. Before=(0+10)/2=5,
    # after=(10+3*30)/4 + delta = 25+delta. Common y alone.
    a, b = result.native.values()
    c, d = result.common.values()
    assert a[0].m_as(u.mm) == 5 and b[0].m_as(u.mm) == 25 + delta
    assert (a[1], b[1], c[1], d[1]) == (0.4, 0.8, 0.2, 0.2)
    assert (a[2].magnitude, b[2].magnitude, c[2].magnitude, d[2].magnitude) == (
        2,
        4,
        1,
        1,
    )
    np.testing.assert_array_equal(a[3], [0.5, 0.5, 0])
    np.testing.assert_array_equal(b[3], [0, 0.25, 0.75])
    np.testing.assert_array_equal(c[3], [0, 1, 0])
    np.testing.assert_array_equal(d[3], [0, 1, 0])
    assert c[0].m_as(u.mm) == 10 and d[0].m_as(u.mm) == 10 + delta
    np.testing.assert_allclose(
        [
            result.native_change.m_as(u.mm),
            result.common_change.m_as(u.mm),
            result.coverage_effect.m_as(u.mm),
        ],
        [20 + delta, delta, 20],
        rtol=0,
        atol=2e-14,
    )


def test_zero_common_support_and_threshold_or_gap():
    rows = [
        ("before", [0, np.nan, np.nan] * u.mm, [False, True, True]),
        ("after", [np.nan, np.nan, 30] * u.mm, [True, True, False]),
    ]
    result = compare(rows)
    assert result.native_change == 30 * u.mm
    assert result.common_change is None and result.coverage_effect is None
    for value in result.common.values():
        assert value[0] is None and value[1] == 0 and value[2] == 0 * u.m**2
        np.testing.assert_array_equal(value[3], [0, 0, 0])
    assert result.common_diagnosis["before"][0] == "insufficient coverage"
    # Missing whole month cannot turn the other month's native support
    # into a common-support result.
    gap = compare([rows[0], ("gap", None, None)])
    assert gap.native["before"][0] == 0 * u.mm and gap.native["gap"] is None
    assert gap.common["before"][0] is None and gap.common["gap"] is None
    assert gap.native_change is gap.common_change is gap.coverage_effect is None
    strict = compare(
        [
            ("before", [0, 10, 30] * u.mm, [False, False, True]),
            ("after", [0, 10, 30] * u.mm, [True, False, False]),
        ],
        minimum_coverage=0.3,
    )
    assert strict.native_change is not None and strict.common_change is None
    assert strict.coverage_effect is None


def test_large_common_level_and_invalid_inputs():
    field = np.array([1e16, 1e16 + 2, 1e16 + 4]) * u.mm
    rows = [("a", field, [False, False, True]), ("b", field, [True, False, False])]
    result = _basin_support_effect(rows, [1, 1, 1] * u.m**2, [1, 1, 1], **OPTIONS)
    # True exact native averages differ by 2 mm although a mean near
    # 1e16 mm can round separately by an entire millimetre or more.
    assert result.native_change == 2 * u.mm and result.common_change == 0 * u.mm
    assert result.coverage_effect == 2 * u.mm
    with pytest.raises(ValueError):
        compare(rows, cell_ids=("x", "x", "z"))
    with pytest.raises(ValueError):
        compare(rows[:1])
    with pytest.raises(ValueError):
        compare([rows[0], ("b", field, [0, 1, 0])])
    with pytest.raises(ValueError):
        compare(rows, minimum_coverage=1.1)
