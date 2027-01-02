"""Explicit weighted datum response on disjoint residual observations."""

from uuid import UUID

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.metrology import Quantity, Source

from pygeoid.estimation._validation_bias_response import _validation_bias_response

TRAIN = ("a", "b")
HELD = ("x", "y")


def row(key, stratum):
    return key, "station-" + key, ("parent-" + key,), stratum, True, True, True


def measured(ids, nominal, modes=None, mask=None):
    return ObservationVector(
        ids,
        Quantity.from_responses(np.asarray(nominal, dtype=float) * u.m, modes or {}),
        mask,
    )


def solve(train, held, **changes):
    options = dict(
        weights={"b": 3, "a": 1},
        training_rows=[row(key, "train") for key in TRAIN],
        held_out_rows=[row(key, "held") for key in HELD],
        withheld_strata=("held",),
        training_complete=True,
        held_out_complete=True,
    )
    return _validation_bias_response(train, held, **(options | changes))


def test_weighted_common_datum_and_induced_covariance():
    common = Source("unknown common datum", False, UUID(int=1))
    training_error = Source("training only", True, UUID(int=2))
    held_error = Source("held only", True, UUID(int=3))
    train = measured(
        TRAIN, [1, 3], {common: [[2], [2]], training_error: [[1, 0], [0, 2]]}
    )
    held = measured(HELD, [8, -1], {common: [[2], [2]], held_error: [[3, 0], [0, 4]]})
    result = solve(train.take(TRAIN[::-1]), held.take(HELD[::-1]))
    assert result.weights == (("a", 0.25), ("b", 0.75))
    assert result.offset.nominal.m_as(u.m) == 2.5
    assert result.training_raw.ids == TRAIN and result.held_out_raw.ids == HELD
    np.testing.assert_array_equal(
        result.training_residuals.values.nominal.m_as(u.m), [-1.5, 0.5]
    )
    actual = result.held_out_residuals.values
    np.testing.assert_array_equal(actual.nominal.m_as(u.m), [5.5, -3.5])
    # Offset responses 1/4 and 3/2 from independent training modes;
    # subtract the same offset from both held-out residuals.
    np.testing.assert_array_equal(
        actual.responses[training_error].toarray(), [[-0.25, -1.5], [-0.25, -1.5]]
    )
    np.testing.assert_array_equal(
        actual.responses[held_error].toarray(), [[3, 0], [0, 4]]
    )
    np.testing.assert_array_equal(actual.responses[common].toarray(), 0)
    # Independent C = diag(9,16) + (1/16+9/4) 11^T.
    expected = np.array([[11.3125, 2.3125], [2.3125, 18.3125]])
    np.testing.assert_array_equal(actual.covariance(actual).m_as(u.m**2), expected)
    # Exact common unresolved source cancels only after subtraction.
    with pytest.raises(ValueError, match="Unknown covariance"):
        result.offset.covariance(result.offset)
    altered = solve(train, measured(HELD, [100, 200]))
    assert altered.offset.nominal == result.offset.nominal
    assert altered.weights == result.weights


def test_zero_weight_and_large_common_offset():
    # Adjacent floats at a large common level; direct anchored centring
    # retains the half-ULP residual when the nominal offset rounds.
    a = 1e15
    b = np.nextafter(a, np.inf)
    step = b - a
    train, held = measured(TRAIN, [a, b]), measured(HELD, [a, b])
    out = solve(train, held, weights={"a": 1e308, "b": 1e308})
    np.testing.assert_array_equal(
        out.held_out_residuals.values.nominal.m_as(u.m), [-step / 2, step / 2]
    )
    one = solve(train, held, weights={"a": 0, "b": 1})
    assert one.offset.nominal.m_as(u.m) == b
    np.testing.assert_array_equal(
        one.held_out_residuals.values.nominal.m_as(u.m), [-step, 0]
    )


@pytest.mark.parametrize(
    "bad",
    [
        {"a": 0, "b": 0},
        {"a": -1, "b": 2},
        {"a": True, "b": 1},
        {"a": float("nan"), "b": 1},
        {"a": 1, "b": float("inf")},
        {"a": 1},
        {"a": 1, "b": 2, "x": 1},
        {"a": 1 * u.m, "b": 2},
    ],
)
def test_invalid_or_test_weights(bad):
    with pytest.raises(ValueError):
        solve(measured(TRAIN, [1, 2]), measured(HELD, [3, 4]), weights=bad)


@pytest.mark.parametrize("overlap", ["id", "station", "ancestor", "prior"])
def test_train_and_test_overlap_rejected(overlap):
    train = measured(TRAIN, [1, 2])
    held = measured(HELD, [3, 4])
    first = list(row("x", "held"))
    options = {}
    if overlap == "id":
        first[0] = "a"
        held = measured(("a", "y"), [3, 4])
    elif overlap == "station":
        first[1] = "station-a"
    elif overlap == "ancestor":
        first[2] = ("parent-b",)
    else:
        options["prior_training"] = ("parent-x",)
    with pytest.raises(ValueError, match="training overlap"):
        solve(train, held, held_out_rows=[tuple(first), row("y", "held")], **options)


def test_mask_unknown_provenance_and_identity_rejected():
    train = measured(TRAIN, [1, 2])
    held = measured(HELD, [3, 4])
    for changes in (
        dict(training_complete=None),
        dict(held_out_complete=False),
        dict(withheld_strata=("train",)),
    ):
        with pytest.raises(ValueError):
            solve(train, held, **changes)
    with pytest.raises(ValueError, match="Missing"):
        solve(train, held.with_mask([False, True]))
    with pytest.raises(ValueError, match="identities"):
        solve(train, measured(("x", "z"), [3, 4]))


def test_cancelling_training_values_retain_small_datum_correction():
    ids = ("a", "b", "c")
    train = measured(ids, [2.0**55, 3.0, -(2.0**55)])
    out = solve(
        train,
        measured(HELD, [1.0, 2.0]),
        weights=dict.fromkeys(ids, 1.0),
        training_rows=[row(key, "train") for key in ids],
    )
    assert out.offset.nominal.m_as(u.m) == pytest.approx(1.0, abs=1e-15)
    np.testing.assert_allclose(
        out.held_out_residuals.values.nominal.m_as(u.m), [0.0, 1.0], rtol=0, atol=1e-15
    )
