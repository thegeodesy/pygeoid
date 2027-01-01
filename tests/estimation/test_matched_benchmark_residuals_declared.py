from math import sqrt

import numpy as np
import pytest
from thegeodesy import u

from pygeoid.estimation._benchmark_pairs import (
    _benchmark_pairs,
    _benchmark_pairs_with_offsets,
)


@pytest.fixture
def control():
    ids = tuple("abcdefgh")
    meta = ("F", "epoch", "zero-tide", "geoid", "datum")
    observed = np.array([1, 3, 5, 4, 8, 10, 100, 99])
    h = observed * u.m
    H = np.zeros(8) * u.m
    left = (ids, np.zeros(8) * u.m, [True] * 6 + [False, True], meta)
    right = (ids[::-1], np.array([1, 1, 3, 3, 3, 1, 1, 1]) * u.m, [True] * 8, meta)
    kw = dict(
        rows=[(k, k, [], "withheld", True, True, True) for k in ids],
        training=["h"],
        withheld_strata=["withheld"],
        training_complete=True,
        kind="orthometric-geoid",
        groups=["A", "A", "A", "B", "B", "C", "D", "A"],
        valid=[True] * 8,
        conventions=meta,
    )
    shifts = (
        {"A": 200 * u.cm, "B": 5 * u.m, "C": 9 * u.m, "D": 0 * u.m},
        {"A": 1 * u.m, "B": 2 * u.m, "C": 6 * u.m, "D": 0 * u.m},
    )
    return h, H, left, right, kw, shifts


def test_unequal_groups_and_common_support(control):
    h, H, left, right, kw, shifts = control
    out = _benchmark_pairs_with_offsets(
        h, H, left, right, regional_shifts=shifts, demean=True, **kw
    )
    raw = _benchmark_pairs(h, H, left, right, **kw)
    assert out.raw[0] == raw[0] and out.raw[2:4] == raw[2:4]
    np.testing.assert_array_equal(out.raw[1], [True] * 6 + [False, False])
    assert out.raw[3] == ("g",)
    for i, expected in enumerate(([1, 3, 5, 4, 8, 10], [0, 2, 4, 1, 5, 7])):
        np.testing.assert_array_equal(
            out.raw[4][i][0].magnitude, [*expected, np.nan, np.nan]
        )
        np.testing.assert_array_equal(
            out.raw[4][i][0].magnitude, raw[4][i][0].magnitude
        )
    for i, squared in enumerate((215, 95)):
        assert out.raw[4][i][2]["raw_rms"].m_as(u.m) == pytest.approx(
            sqrt(squared / 6), abs=2e-14, rel=0
        )
        assert out.raw[4][i][2]["count"] == 6
        corrected = out.corrected[i]
        np.testing.assert_allclose(
            corrected[0].m_as(u.m),
            [-1, 1, 3, -1, 3, 1, np.nan, np.nan],
            atol=2e-14,
            rtol=0,
        )
        assert corrected[2]["raw_rms"].m_as(u.m) == pytest.approx(
            sqrt(22 / 6), abs=2e-14, rel=0
        )
        assert corrected[2]["mean"].m_as(u.m) == pytest.approx(1, abs=2e-14, rel=0)
        assert corrected[1]["D"]["count"] == 0
        diagnostic = out.demeaning[i]
        np.testing.assert_array_equal(
            diagnostic.residuals.m_as(u.m), [-2, 0, 2, -2, 2, np.nan, np.nan, np.nan]
        )
        assert diagnostic.count == 5
        assert diagnostic.rms.m_as(u.m) == pytest.approx(sqrt(16 / 5), abs=2e-14, rel=0)
        assert diagnostic.groups["A"]["status"] == "available"
        assert diagnostic.groups["C"] == dict(count=1, status="singleton", rms=None)
        assert diagnostic.groups["D"] == dict(count=0, status="empty", rms=None)
    assert out.shifts[0]["A"].m_as(u.m) == pytest.approx(2)
    assert out.raw[4][0][2]["mean"].magnitude == pytest.approx(31 / 6)
    assert out.raw[4][1][2]["mean"].magnitude == pytest.approx(19 / 6)


def test_optional_diagnostics_and_invalid_shifts(control):
    h, H, left, right, kw, shifts = control
    out = _benchmark_pairs_with_offsets(h, H, left, right, **kw)
    assert out.shifts is out.corrected is out.demeaning is None
    for bad in (
        ({"A": 0 * u.m}, shifts[1]),
        (shifts[0] | {"D": np.nan * u.m}, shifts[1]),
        (shifts[0] | {"A": [0, 1] * u.m}, shifts[1]),
    ):
        with pytest.raises(ValueError):
            _benchmark_pairs_with_offsets(h, H, left, right, regional_shifts=bad, **kw)
    with pytest.raises(ValueError):
        _benchmark_pairs_with_offsets(h, H, left, right, demean=1, **kw)
    # No group has enough retained records for a demeaned score.
    out = _benchmark_pairs_with_offsets(
        h, H, left, right, demean=True, **(kw | {"groups": list("ABCDEFGH")})
    )
    assert all(d.count == 0 and d.rms is None for d in out.demeaning)
