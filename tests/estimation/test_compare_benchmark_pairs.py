import numpy as np
import pytest
from thegeodesy import u

from pygeoid.estimation._benchmark_pairs import _benchmark_pairs


def test_shared():
    ids = ("a", "b", "c")
    metadata = ("F", "epoch", "zero-tide", "geoid", "datum")
    rows = [(k, k, [], "held", True, True, True) for k in ids]
    left = (ids, [0, 0, 0] * u.m, [True, True, False], metadata)
    right = (ids[::-1], [1, 1, 1] * u.m, [True, True, True], metadata)
    kw = dict(
        rows=rows,
        training=[],
        withheld_strata=["held"],
        training_complete=True,
        kind="orthometric-geoid",
        groups=["A", "A", "B"],
        valid=[True] * 3,
        conventions=metadata,
    )
    _, mask, _, missing, (a, b) = _benchmark_pairs(
        [2, 4, 8] * u.m, [1] * 3 * u.m, left, right, **kw
    )
    assert mask.tolist() == [True, True, False] and missing == ("c",)
    assert a[2]["mean"].magnitude == 2 and b[2]["mean"].magnitude == 1
    assert a[2]["raw_rms"].magnitude == pytest.approx(np.sqrt(5))
    for invalid in [
        dict(valid=True),
        dict(valid=np.ma.array([True] * 3, mask=[True, False, False])),
    ]:
        with pytest.raises(ValueError):
            _benchmark_pairs(
                [2, 4, 8] * u.m, [1] * 3 * u.m, left, right, **(kw | invalid)
            )
    for bad in [(), ("F",)]:
        with pytest.raises(ValueError):
            _benchmark_pairs(
                [2, 4, 8] * u.m,
                [1] * 3 * u.m,
                (*left[:3], bad),
                (*right[:3], bad),
                **(kw | dict(conventions=bad)),
            )
    with pytest.raises(ValueError):
        _benchmark_pairs(
            [2, 4, 8] * u.m, [1] * 3 * u.m, (ids, [1] * 4 * u.m, *left[2:]), right, **kw
        )
    # Asymmetric predictions detect failure to reorder the actual observations.
    shifted = (ids[::-1], [7, 3, 1] * u.m, [True] * 3, metadata)
    r = _benchmark_pairs([2, 4, 8] * u.m, [1] * 3 * u.m, left, shifted, **kw)
    assert r[-1][1][2]["raw_rms"].magnitude == 0
