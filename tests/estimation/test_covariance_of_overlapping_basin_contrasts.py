import numpy as np
import pytest
from thegeodesy import u

from pygeoid.estimation._basin_contrast import _basin_contrast
from pygeoid.models._basin_support import _nested_basin


def test_overlapping_modes_and_coverage():
    rows = [
        ("a", [2, 4, 8] * u.mm, [False, False, False]),
        ("b", [3, 5, np.nan] * u.mm, [False, False, True]),
        ("gap", None, None),
    ]
    areas = [1, 2, 3] * u.m**2
    left, right = [1, 1, 0], [0, 1, 1]
    modes = {
        "a": {"common": [2, 2, 2] * u.mm, "signed": [1, -2, 3] * u.mm},
        "b": {"common": [2, 2, np.nan] * u.mm, "signed": [-1, 2, np.nan] * u.mm},
    }
    kw = dict(
        cell_ids=("x", "y", "z"),
        minimum_coverage=0.4,
        unit=u.mm,
        policy="monthly",
        source_names=("common", "signed"),
        modes=modes,
    )
    result = _basin_contrast(rows, areas, left, right, **kw)
    assert result.months == ("a", "b")
    assert result.sources == ("common", "signed")
    assert result.monthly["gap"] is None
    assert result.right.monthly["b"][1] == 0.4
    # Independent exact weights: left (1,2,0)/3, right (0,2,3)/5,
    # second month right only cell y. Common mode cancels.
    expected = np.array([[0, -2], [0, -1]])
    np.testing.assert_allclose(
        result.responses.m_as(u.mm), expected, atol=2e-15, rtol=0
    )
    np.testing.assert_allclose(
        result.covariance.m_as(u.mm**2), [[4, 2], [2, 1]], atol=8e-15, rtol=0
    )
    np.testing.assert_allclose(
        [result.monthly[m].m_as(u.mm) for m in result.months],
        [10 / 3 - 32 / 5, 13 / 3 - 5],
        atol=2e-15,
        rtol=0,
    )
    identical = _basin_contrast(rows, areas, left, left, **kw)
    np.testing.assert_array_equal(identical.covariance.m_as(u.mm**2), np.zeros((2, 2)))
    strict = _basin_contrast(
        rows, areas, left, right, **(kw | {"minimum_coverage": 0.5})
    )
    assert strict.months == ("a",) and strict.monthly["b"] is None
    assert strict.right.monthly["b"][1] == 0.4
    with pytest.raises(ValueError):
        _basin_contrast(
            rows, areas, left, right, **(kw | {"source_names": ("common", "wrong")})
        )
    # Nested coarse aggregation retains represented area independently for each
    # basin, not a single unweighted coarse-cell average.
    for fractions, reference in ((left, result.left), (right, result.right)):
        nested = _nested_basin(
            rows,
            areas,
            fractions,
            cell_ids=kw["cell_ids"],
            parent_ids=("p", "q"),
            parent_areas=[3, 3] * u.m**2,
            parent_for_cell={"x": "p", "y": "p", "z": "q"},
            minimum_coverage=0.4,
            unit=u.mm,
            policy="monthly",
        )
        for m in result.months:
            assert nested["parent"][m][0].m_as(u.mm) == pytest.approx(
                reference.monthly[m][0].m_as(u.mm), abs=2e-15
            )


def test_empty_and_nested_signed_modes():
    areas = [1, 2, 3] * u.m**2
    labels = ("x", "y", "z")
    left, right = [1, 0.5, 0.25], [0.5, 1, 1]
    mask = [False, True, False]
    rows = [("a", [1, np.nan, 7] * u.mm, mask)]
    fields = {"a": {"m": [2, np.nan, -3] * u.mm}}
    kw = dict(
        cell_ids=labels,
        minimum_coverage=0,
        unit=u.mm,
        policy="monthly",
        source_names=("m",),
        modes=fields,
    )
    result = _basin_contrast(rows, areas, left, right, **kw)
    # Independently aggregate the signed field using supplied nested geometry.
    nested = []
    for fractions in (left, right):
        history = _nested_basin(
            [("a", fields["a"]["m"], mask)],
            areas,
            fractions,
            cell_ids=labels,
            parent_ids=("p", "q"),
            parent_areas=[3, 3] * u.m**2,
            parent_for_cell={"x": "p", "y": "p", "z": "q"},
            minimum_coverage=0,
            unit=u.mm,
            policy="monthly",
        )
        nested.append(history["parent"]["a"][0].m_as(u.mm))
    expected = nested[0] - nested[1]
    assert result.responses.m_as(u.mm)[0, 0] == pytest.approx(expected, abs=2e-15)
    assert result.covariance.m_as(u.mm**2)[0, 0] == pytest.approx(
        expected**2, abs=2e-15
    )
    empty = _basin_contrast(
        [("missing", None, None)], areas, left, right, **(kw | {"modes": {}})
    )
    assert empty.months == () and empty.covariance.shape == (0, 0)
    assert empty.monthly == {"missing": None}


def test_common_level_cancels_before_rounding_the_two_basin_means():
    # The field values are exactly representable, but their mean is not.
    values = [1e16, 1e16 + 2] * u.mm
    result = _basin_contrast(
        [("a", values, [False, False])],
        [1, 1] * u.m**2,
        [1, 1],
        [1, 0],
        cell_ids=("x", "y"),
        minimum_coverage=0,
        unit=u.mm,
        policy="monthly",
        source_names=("shared",),
        modes={"a": {"shared": values}},
    )
    assert result.monthly["a"] == 1 * u.mm
    np.testing.assert_array_equal(result.responses.m_as(u.mm), [[1]])
    np.testing.assert_array_equal(result.covariance.m_as(u.mm**2), [[1]])
