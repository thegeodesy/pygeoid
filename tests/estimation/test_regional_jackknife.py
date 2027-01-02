"""Independent unequal-region deletion estimates on paired holdout support."""

from math import sqrt

import numpy as np
import pytest
from thegeodesy import u

from pygeoid.estimation._regional_jackknife import _regional_jackknife

IDS = ("a", "b", "c", "d", "e", "missing", "trained")
GROUPS = ("A", "A", "B", "C", "C", "D", "E")
META = ("F", "epoch", "zero-tide", "geoid", "datum")


def evaluate(**changes):
    rows = [
        (k, k, ["prior"] if k == "trained" else [], g, True, True, True)
        for k, g in zip(IDS, GROUPS, strict=True)
    ]
    left = (IDS, np.zeros(len(IDS)) * u.m, [True] * len(IDS), META)
    # Independent signed r_left-r_right = right prediction-left prediction.
    right = (
        IDS[::-1],
        np.array([1, 3, 5, -1, 1, 90, 99][::-1]) * u.m,
        [True, False, True, True, True, True, True],
        META,
    )
    return _regional_jackknife(
        np.full(len(IDS), 10) * u.m,
        np.full(len(IDS), 2) * u.m,
        left,
        right,
        **(
            dict(
                rows=rows,
                training=("prior",),
                withheld_strata=GROUPS,
                training_complete=True,
                kind="orthometric-geoid",
                groups=GROUPS,
                valid=[True] * len(IDS),
                conventions=META,
                aggregation="pooled",
            )
            | changes
        ),
    )


@pytest.mark.parametrize(
    "aggregation,bias,replicates,mean,spread",
    [
        ("pooled", 9 / 5, (5 / 3, 1, 3), 17 / 9, 4 * sqrt(7) / 9),
        ("equal-strata", 7 / 3, (2.5, 1, 3.5), 7 / 3, sqrt(19) / 3),
    ],
)
def test_independent_delete_region(aggregation, bias, replicates, mean, spread):
    out = evaluate(aggregation=aggregation)
    assert out.labels == IDS and out.common.tolist() == [True] * 5 + [False, False]
    assert out.unavailable == ("missing",) and "training overlap" in out.exclusions[-1]
    assert out.bias.m_as(u.m) == pytest.approx(bias, rel=0, abs=2e-15)
    assert tuple(r.region for r in out.replicates) == ("A", "B", "C", "D", "E")
    assert [r.omitted for r in out.replicates] == [
        ("a", "b"),
        ("c",),
        ("d", "e"),
        (),
        (),
    ]
    assert [r.retained for r in out.replicates[:3]] == [
        ("c", "d", "e"),
        ("a", "b", "d", "e"),
        ("a", "b", "c"),
    ]
    np.testing.assert_allclose(
        [r.bias.m_as(u.m) for r in out.replicates[:3]], replicates, rtol=0, atol=2e-15
    )
    assert all(r.bias is None for r in out.replicates[3:])
    assert out.replicate_mean.m_as(u.m) == pytest.approx(mean, rel=0, abs=2e-15)
    assert out.sensitivity.m_as(u.m) == pytest.approx(spread, rel=0, abs=2e-15)


def test_two_region_boundary_and_rejection():
    out = evaluate(valid=[True, True, True, False, False, False, False])
    assert out.bias.m_as(u.m) == 3
    assert [r.bias.m_as(u.m) for r in out.replicates[:2]] == [5, 2]
    assert out.sensitivity.m_as(u.m) == 1.5
    with pytest.raises(ValueError, match="two valid regions"):
        evaluate(valid=[True, True, False, False, False, False, False])
    with pytest.raises(ValueError, match="complete training"):
        evaluate(training_complete=None)
    with pytest.raises(ValueError, match="aggregation"):
        evaluate(aggregation="guess")


def test_small_model_difference_survives_large_common_height():
    ids = ("p", "q")
    rows = [(k, k, (), k, True, True, True) for k in ids]
    valid = [True, True]
    # Two predictions differ by 1 and 3 mm, even when the reference
    # subtraction cannot resolve either difference in binary64.
    result = _regional_jackknife(
        [2.0**50, 2.0**50] * u.m,
        [0.0, 0.0] * u.m,
        (ids, [0.0, 0.0] * u.m, valid, META),
        (ids[::-1], [3.0, 1.0] * u.mm, valid, META),
        rows=rows,
        training=(),
        withheld_strata=ids,
        training_complete=True,
        kind="orthometric-geoid",
        groups=ids,
        valid=valid,
        conventions=META,
        aggregation="pooled",
    )
    assert result.bias.m_as(u.mm) == pytest.approx(2.0)
    assert result.sensitivity.m_as(u.mm) == pytest.approx(1.0)


@pytest.mark.parametrize("training", [(" prior",), ("unspecified",)])
def test_reject_ambiguous_training_provenance(training):
    with pytest.raises(ValueError):
        evaluate(training=training)
