"""Independent weighted RMS contrasts on identical benchmark support."""

from math import sqrt

import numpy as np
import pytest
from thegeodesy import u

from pygeoid.estimation._paired_validation_rms import _paired_validation_rms

LABELS = tuple("abcdefg")
LEFT = [1, 1, 2, 5, 999, np.nan, 7] * u.m
RIGHT = [2, 2, 3, 4, np.nan, 999, 7] * u.m
OPTIONS = dict(
    labels=LABELS,
    groups=("north",) * 3 + ("south", "east", "east", "west"),
    native_left=[True] * 5 + [False, True],
    native_right=[True] * 4 + [False, True, True],
    common=[True] * 4 + [False] * 3,
    exclusion_reasons=[()] * 6 + [("independence unknown",)],
    weights=dict(zip(LABELS, (2, 1, 1, 1, 100, 100, 100), strict=True)),
    aggregation="pooled",
)


def test_weighted_common_support_and_unbalanced_regions():
    pooled = _paired_validation_rms(LEFT, RIGHT, **OPTIONS)
    equal = _paired_validation_rms(
        LEFT, RIGHT, **(OPTIONS | dict(aggregation="equal-strata"))
    )
    for result in (pooled, equal):
        assert result.labels == LABELS
        np.testing.assert_array_equal(result.common, [True] * 4 + [False] * 3)
        assert result.exclusions[-3:] == (
            ("right native exclusion",),
            ("left native exclusion",),
            ("independence unknown",),
        )
        assert result.regions["east"].count == result.regions["west"].count == 0
        assert result.regions["east"].difference is None
        assert result.regions["north"].count == 3 and result.regions["south"].count == 1
        # North weighted MSE: (2*1+1+4)/4=7/4 vs (2*4+4+9)/4=21/4.
        assert result.regions["north"].left.m_as(u.m) == pytest.approx(
            sqrt(7 / 4), abs=2e-15
        )
        assert result.regions["north"].right.m_as(u.m) == pytest.approx(
            sqrt(21 / 4), abs=2e-15
        )
        assert result.regions["south"].difference == -1 * u.m
        assert result.aggregate.count == 4
    assert dict(pooled.weights) == dict(
        zip(LABELS, (0.4, 0.2, 0.2, 0.2, 0, 0, 0), strict=True)
    )
    assert dict(equal.weights) == dict(
        zip(LABELS, (0.25, 0.125, 0.125, 0.5, 0, 0, 0), strict=True)
    )
    # Pooled weighted MSE 32/5 vs 37/5; equal strata MSE
    # (7/4+25)/2=107/8 vs (21/4+16)/2=85/8.
    for result, a, b in (
        (pooled, sqrt(32 / 5), sqrt(37 / 5)),
        (equal, sqrt(107 / 8), sqrt(85 / 8)),
    ):
        assert result.aggregate.left.m_as(u.m) == pytest.approx(a, abs=2e-15, rel=0)
        assert result.aggregate.right.m_as(u.m) == pytest.approx(b, abs=2e-15, rel=0)
        assert result.aggregate.difference.m_as(u.m) == pytest.approx(
            b - a, abs=2e-15, rel=0
        )
    assert (
        pooled.aggregate.difference > 0 * u.m and equal.aggregate.difference < 0 * u.m
    )


@pytest.mark.parametrize("aggregation", ["pooled", "equal-strata"])
def test_exchanged_models_reverse_sign(aggregation):
    options = OPTIONS | dict(aggregation=aggregation)
    forward = _paired_validation_rms(LEFT, RIGHT, **options)
    reverse = _paired_validation_rms(
        RIGHT,
        LEFT,
        **(
            options
            | dict(
                native_left=options["native_right"], native_right=options["native_left"]
            )
        ),
    )
    assert reverse.weights == forward.weights
    assert reverse.aggregate.left == forward.aggregate.right
    assert reverse.aggregate.right == forward.aggregate.left
    assert reverse.aggregate.difference == -forward.aggregate.difference
    for name in ("north", "south"):
        assert reverse.regions[name].difference == -forward.regions[name].difference


@pytest.mark.parametrize("scale", [1e-200, 1.0, 1e200])
def test_zero_and_extreme_weighted_rms(scale):
    result = _paired_validation_rms(
        [0, 0] * u.m,
        [scale, 2 * scale] * u.m,
        labels=("a", "b"),
        groups=("R", "R"),
        native_left=[True, True],
        native_right=[True, True],
        common=[True, True],
        exclusion_reasons=((), ()),
        weights={"a": 1e308, "b": 1e308},
        aggregation="pooled",
    )
    assert result.aggregate.left == 0 * u.m
    assert result.aggregate.right.m_as(u.m) == pytest.approx(
        sqrt(2.5) * scale, rel=2e-15, abs=0
    )
    assert result.aggregate.difference == result.aggregate.right


@pytest.mark.parametrize(
    "changes",
    [
        dict(common=[False] * 7, exclusion_reasons=[("excluded",)] * 7),
        dict(common=[True] * 7),
        dict(weights={}),
        dict(weights=OPTIONS["weights"] | {"a": 0}),
        dict(weights=OPTIONS["weights"] | {"a": -1}),
        dict(weights=OPTIONS["weights"] | {"a": True}),
        dict(weights=OPTIONS["weights"] | {"a": np.nan}),
        dict(weights=OPTIONS["weights"] | {"a": 1 * u.m}),
        dict(weights=OPTIONS["weights"] | {"extra": 1}),
        dict(aggregation="average-rms"),
    ],
)
def test_invalid_common_support_or_weights(changes):
    with pytest.raises(ValueError):
        _paired_validation_rms(LEFT, RIGHT, **(OPTIONS | changes))
