import numpy as np
import pytest
from thegeodesy import u

from pygeoid.models._basin_support import _basin_support


def test_common():
    rows = [
        ("Jan", np.array([1, 4, 7]) * u.m, [False, False, True]),
        ("Feb", None, None),
        ("Mar", np.array([2, 5, 8]) * u.m, [False, True, False]),
    ]
    kw = dict(cell_ids=("north", "mid", "south"), minimum_coverage=0.2, unit=u.m)
    a, d = _basin_support(
        rows, np.array([2, 3, 4]) * u.m**2, [1, 1, 0.5], policy="intersection", **kw
    )
    assert a["Jan"][0].magnitude == 1 and a["Mar"][0].magnitude == 2
    assert a["Feb"] is None and d["Jan"][1].m_as(u.m**2) == 5
    b, _ = _basin_support(
        rows, np.array([2, 3, 4]) * u.m**2, [1, 1, 0.5], policy="monthly", **kw
    )
    assert b["Jan"][0].magnitude == pytest.approx(2.8)
    c, _ = _basin_support(
        rows,
        np.array([2, 3, 4]) * u.m**2,
        [1, 1, 0.5],
        policy="intersection",
        **(kw | dict(minimum_coverage=0.5)),
    )
    assert c["Jan"][0] is None
    _, missing = _basin_support(
        [("Jan", None, None)],
        np.array([2, 2], dtype=np.uint8) * u.m**2,
        np.array([1, 1]),
        policy="monthly",
        cell_ids=("a", "b"),
        minimum_coverage=0,
        unit=u.m,
    )
    assert missing["Jan"][1].m_as(u.m**2) == 4
    with pytest.raises(ValueError):
        _basin_support(
            [("Jan", None, None)],
            [-1, 2] * u.m**2,
            [1, 1],
            policy="monthly",
            cell_ids=("a", "b"),
            minimum_coverage=0,
            unit=u.m,
        )
    cells = iter(["a", "b"])
    _, gaps = _basin_support(
        [("Jan", None, None)],
        [1, 2] * u.m**2,
        [1, 1],
        policy="monthly",
        cell_ids=cells,
        minimum_coverage=0,
        unit=u.m,
    )
    assert gaps["Jan"][1] == 3 * u.m**2
    _, holes = _basin_support(
        [("Feb", [1, 2] * u.m, (False, True))],
        [1e17, 1] * u.m**2,
        [1, 1],
        policy="monthly",
        cell_ids=("a", "b"),
        minimum_coverage=0,
        unit=u.m,
    )
    assert holes["Feb"][1] == 1 * u.m**2
