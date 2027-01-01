import numpy as np
import pytest
from thegeodesy import u

from pygeoid.models._basin_support import _nested_basin


@pytest.mark.parametrize("policy", ["monthly", "intersection"])
@pytest.mark.parametrize("equal", [True, False])
def test_nested_histories(policy, equal):
    areas = [1, 1, 1, 1] if equal else [1, 3, 2, 2]
    # Fine overlap: equal areas [1, .5, .5, 1]; unequal [1, 1.5, 1, 2].
    rows = [
        ("Jan", [2, 4, 6, 8] * u.mm, [False, False, False, False]),
        ("Feb", [100, 200, 300, 400] * u.cm, [False, True, False, True]),
        ("Mar", None, None),
    ]
    kw = dict(
        cell_ids=("a", "b", "c", "d"),
        parent_ids=("A", "B"),
        parent_areas=[sum(areas[:2]), sum(areas[2:])] * u.m**2,
        parent_for_cell={"a": "A", "b": "A", "c": "B", "d": "B"},
        minimum_coverage=0.3,
        unit=u.mm,
        policy=policy,
    )
    result = _nested_basin(rows, areas * u.m**2, [1, 0.5, 0.5, 1], **kw)
    weights = np.array(areas) * [1, 0.5, 0.5, 1]
    full = np.array([sum(weights[:2]), sum(weights[2:])])
    np.testing.assert_array_equal(
        result["parent_areas"].m_as(u.m**2), kw["parent_areas"].m_as(u.m**2)
    )
    np.testing.assert_array_equal(
        result["parent_fractions"], full / kw["parent_areas"].m_as(u.m**2)
    )
    for key, fine_vals in (("Jan", [2, 4, 6, 8]), ("Feb", [1000, 2000, 3000, 4000])):
        valid = np.array(
            [True, False, True, False]
            if key == "Feb" or policy == "intersection"
            else [True] * 4
        )
        rep = np.array([sum(weights[:2] * valid[:2]), sum(weights[2:] * valid[2:])])
        np.testing.assert_array_equal(result["represented"][key].m_as(u.m**2), rep)
        np.testing.assert_array_equal(result["missing"][key].m_as(u.m**2), full - rep)
        expected = sum(weights * valid * fine_vals) / sum(rep)
        np.testing.assert_allclose(
            result["fine"][key][0].m_as(u.mm), expected, rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(
            result["parent"][key][0].m_as(u.mm), expected, rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(
            result["parent"][key][-1], rep / sum(rep), rtol=0, atol=1e-15
        )
        assert result["parent"][key][1] == sum(rep) / sum(full)
    assert result["fine"]["Mar"] is result["parent"]["Mar"] is None
    np.testing.assert_array_equal(result["missing"]["Mar"].m_as(u.m**2), full)
    np.testing.assert_array_equal(result["represented"]["Mar"].m_as(u.m**2), [0, 0])
    inadequate = _nested_basin(
        rows, areas * u.m**2, [1, 0.5, 0.5, 1], **(kw | dict(minimum_coverage=0.9))
    )
    assert inadequate["parent"]["Feb"][0] is None
    assert inadequate["represented"]["Feb"].m_as(u.m**2).sum() > 0
    for change in (
        dict(cell_ids=("a", "a", "c", "d")),  # repeated physical seam
        dict(parent_ids=("A", "A")),
        dict(parent_for_cell={"a": "A", "b": "A", "c": "B"}),
        dict(parent_for_cell={"a": "A", "b": "B", "c": "B", "d": "B"}),
        dict(parent_areas=[sum(areas[:2]) + 1, sum(areas[2:])] * u.m**2),
    ):
        with pytest.raises(ValueError):
            _nested_basin(rows, areas * u.m**2, [1, 0.5, 0.5, 1], **(kw | change))


def test_unrepresented_parent_and_zero_fraction():
    result = _nested_basin(
        [("Jan", [2, np.nan, np.nan, np.nan] * u.mm, [False, False, True, True])],
        [1, 1, 1, 1] * u.m**2,
        [1, 0, 1, 1],
        cell_ids=("a", "b", "c", "d"),
        parent_ids=("A", "B"),
        parent_areas=[0.000002, 0.000002] * u.km**2,
        parent_for_cell={"a": "A", "b": "A", "c": "B", "d": "B"},
        minimum_coverage=0,
        unit=u.mm,
        policy="monthly",
    )
    assert result["parent_values"]["Jan"][0].m_as(u.mm) == 2
    assert np.isnan(result["parent_values"]["Jan"][1].m_as(u.mm))
    np.testing.assert_array_equal(result["parent"]["Jan"][-1], [1, 0])
    assert result["parent"]["Jan"][1] == 1 / 3
    np.testing.assert_array_equal(result["missing"]["Jan"].m_as(u.m**2), [0, 2])
