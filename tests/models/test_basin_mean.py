import numpy as np
import pytest
from thegeodesy import u

from pygeoid.models._basin_mean import _basin_mean


def test_mean():
    a = [2, 4, 6, 0] * u.m**2
    kw = dict(cell_ids=["a", "b", "c", "d"], minimum_coverage=0.5)
    mean, coverage, effective, w = _basin_mean(
        [1, 4, np.nan, np.nan] * u.m,
        a,
        [1, 0.5, 0.5, 1],
        [False, False, True, False],
        **kw,
    )
    assert mean.magnitude == 2.5 and coverage == 4 / 7 and effective.magnitude == 4
    np.testing.assert_array_equal(w, [0.5, 0.5, 0, 0])
    assert w @ np.ones(4) == 1
    assert _basin_mean([3] * 4 * u.m, a, [1, 0.5, 0.5, 1], [False] * 4, **kw)[
        0
    ].magnitude == pytest.approx(3)
    with pytest.raises(ValueError, match="duplicate"):
        _basin_mean(
            [1] * 4 * u.m,
            a,
            [1] * 4,
            [False] * 4,
            **(kw | {"cell_ids": ["a", "b", "c", "a"]}),
        )
    with pytest.raises(ValueError, match="coverage"):
        _basin_mean([1] * 4 * u.m, a, [1] * 4, [True] * 4, **kw)


def test_full_coverage_with_zero_area_and_units():
    areas = np.array([0.1, 0, 0.2, 0, 0.3, 0, 0.4, 0])
    kw = dict(cell_ids=tuple(range(8)), minimum_coverage=1)
    args = ([1] * 8 * u.m, areas * u.km**2, [1] * 8, [False] * 8)
    mean, coverage, area, w = _basin_mean(*args, **kw)
    assert coverage == 1 and area.m_as(u.m**2) == pytest.approx(1e6)
    np.testing.assert_allclose(w, areas, rtol=0, atol=1e-15)
    with pytest.raises(ValueError):
        _basin_mean(*args, **(kw | {"cell_ids": tuple(range(7)) + (np.nan,)}))
    with pytest.raises((TypeError, ValueError)):
        _basin_mean(args[0], args[1], np.ma.masked_all(8), args[3], **kw)


def test_no_missing_area_means_full_coverage():
    # Summing all areas and positive areas separately can differ by one ulp.
    areas = np.array([0.1, 0, 0.1, 0, 0.3, 0, 0.1, 0]) * u.m**2
    _, coverage, _, _ = _basin_mean(
        [2] * 8 * u.m,
        areas,
        [1] * 8,
        [False] * 8,
        cell_ids=range(8),
        minimum_coverage=1,
    )
    assert coverage == 1
