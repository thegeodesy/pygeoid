"""Synthetic common-support, stratification and aggregation controls."""

import numpy as np
import pytest
from thegeodesy import u

from pygeoid.estimation._regional_comparison import _regional_comparison


def example(**overrides):
    options = dict(
        labels=list("abcdefgh"),
        groups=["north"] * 4 + ["south"] + ["east"] * 2 + ["west"],
        native_left=[True] * 6 + [False, True],
        native_right=[True] * 5 + [False, True, True],
        common=[True] * 5 + [False] * 3,
        exclusion_reasons=[()] * 7 + [("independence unknown",)],
        aggregation="pooled",
    )
    return _regional_comparison(
        [1, 1, 1, 1, 5, 20, np.nan, 10] * u.m,
        [2, 2, 2, 2, 4, np.nan, 20, 10] * u.m,
        **(options | overrides),
    )


def test_coverage_and_rank_reversal():
    p = example()
    e = example(aggregation="equal-strata")
    np.testing.assert_array_equal(p.common, [1] * 5 + [0] * 3)
    assert [s["count"] for s in p.pooled["native"]] == [7, 7]
    assert [s["count"] for s in p.pooled["common"]] == [5, 5]
    assert [s["count"] for s in p.regions["east"]["native"]] == [1, 1]
    assert p.regions["east"]["common"][0]["raw_rms"] is None
    assert p.regions["east"]["status"] == "empty"
    assert p.regions["south"]["status"] == "singleton"
    assert p.regions["south"]["common"][0]["count"] == 1
    assert p.regions["south"]["correlation"] is None
    assert p.regions["north"]["correlation"] is None
    assert p.pooled["correlation"] == pytest.approx(1, abs=1e-15)
    assert p.exclusions[-3:] == (
        ("right native exclusion",),
        ("left native exclusion",),
        ("independence unknown",),
    )
    pooled = [v.m_as(u.m) for v in p.aggregate_rms]
    equal = [v.m_as(u.m) for v in e.aggregate_rms]
    np.testing.assert_allclose(pooled, np.sqrt([29 / 5, 32 / 5]), rtol=1e-14)
    np.testing.assert_allclose(equal, np.sqrt([13, 10]), rtol=1e-14)
    assert pooled[0] < pooled[1] and equal[0] > equal[1]


def test_entire_common_support_empty_and_negative_correlation():
    p = example(common=[False] * 8, exclusion_reasons=[("excluded",)] * 8)
    assert p.aggregate_rms == (None, None)
    assert p.pooled["correlation"] is None
    p = _regional_comparison(
        [100, 200, 300] * u.cm,
        [3, 2, 1] * u.m,
        labels=["a", "b", "c"],
        groups=["x"] * 3,
        native_left=[True] * 3,
        native_right=[True] * 3,
        common=[True] * 3,
        exclusion_reasons=[()] * 3,
        aggregation="pooled",
    )
    assert p.regions["x"]["correlation"] == pytest.approx(-1, abs=1e-15)
    assert p.aggregate_rms[0].m_as(u.m) == pytest.approx(np.sqrt(14 / 3))


@pytest.mark.parametrize(
    "invalid",
    [
        {"common": [True] * 8},
        {"common": [False] * 8},
        {"native_left": [True] * 8},
        {"aggregation": "average-rms"},
        {"labels": ["a"] * 8},
        {"groups": np.ma.array(["x"] * 8, mask=[True] + [False] * 7)},
        {"native_right": np.ma.array([True] * 8, mask=[True] + [False] * 7)},
    ],
)
def test_rejected(invalid):
    with pytest.raises(ValueError):
        example(**invalid)


@pytest.mark.parametrize("scale", [1e-200, 1.0, 1e200])
def test_summary_preserves_representable_variation(scale):
    # The two adjacent numbers have a midpoint between binary64 values.
    values = np.array([scale, np.nextafter(scale, np.inf)])
    expected = (values[1] - values[0]) / 2
    result = _regional_comparison(
        values * u.m,
        [1, 2] * u.m,
        labels=["first", "second"],
        groups=["one", "one"],
        native_left=[True, True],
        native_right=[True, True],
        common=[True, True],
        exclusion_reasons=[(), ()],
        aggregation="pooled",
    )

    summary = result.pooled["common"][0]
    assert summary["centred_rms"].m_as(u.m) == pytest.approx(expected, rel=2e-15, abs=0)
    assert summary["raw_rms"].m_as(u.m) == pytest.approx(scale, rel=2e-15, abs=0)
    assert result.pooled["correlation"] == pytest.approx(1.0, rel=2e-15)
