import numpy as np
import pytest
from thegeodesy import u

from pygeoid.models._basin_mean import _monthly_basin


def test_monthly():
    r = [
        ("Jan", [1, 3] * u.m, [False, False]),
        ("Feb", None, None),
        ("Mar", [100, 200] * u.cm, [False, True]),
    ]
    kw = dict(cell_ids=["a", "b"], minimum_coverage=0.25, unit=u.m)
    out = _monthly_basin(r, [1, 3] * u.m**2, [1, 1], **kw)
    assert out["Jan"][0].magnitude == 2.5 and out["Feb"] is None
    assert out["Mar"][0].magnitude == 1 and out["Mar"][1] == 0.25
    np.testing.assert_array_equal(out["Mar"][-1], [1, 0])
    with pytest.raises(ValueError):
        _monthly_basin(r, [1, 3] * u.m**2, [1, 1], **(kw | {"cell_ids": ["a", "a"]}))
    with pytest.raises(ValueError):
        _monthly_basin(r, [1, 3] * u.m**2, [1, 1], **(kw | {"cell_ids": {"a", "b"}}))
    restricted = _monthly_basin(
        r, [1, 3] * u.m**2, [1, 1], **(kw | {"minimum_coverage": 0.5})
    )
    assert restricted["Feb"] is None
    invalid, coverage, area, w = restricted["Mar"]
    assert invalid is None and coverage == 0.25 and area == 1 * u.m**2
    np.testing.assert_array_equal(w, [0, 0])
