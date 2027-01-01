import numpy as np
import pytest

from pygeoid.estimation._temporal_responses import (
    _epoch_response_row,
    _temporal_responses,
)
from pygeoid.models._epoch_coefficients import _epoch_coefficients
from pygeoid.models._interval_coefficients import _interval_coefficients


def _rows():
    # All use the same numerical year convention and the same coefficient
    # source identities; zero S00 is explicit in the interval assembly.
    entry = (0, 4, [2, 0], [("linear", [3, 0], 0, None), ("cosine", [4, 0], 0, 2)])
    snapshot, factors = _epoch_coefficients(
        0, [[entry]], year=1, convention="synthetic years"
    )
    snap = _epoch_response_row(factors[0], base_id="base", term_ids=("trend", "cycle"))
    c = [
        ("base", (0, 4, "constant", 2, 0, None)),
        ("trend", (0, 4, "linear", 3, 0, None)),
        ("cycle", (0, 4, "cosine", 4, 0, 2)),
    ]
    s = [("explicit S00", (0, 4, "constant", 0, 0, None))]
    m1, w1 = _interval_coefficients(0, [(c, s)], start=0, end=2)
    m2, w2 = _interval_coefficients(0, [(c, s)], start=0, end=4)
    assert snapshot.cosine[0] == 1 and m1.cosine[0] == 5 and m2.cosine[0] == 8
    return {
        "snapshot": snap,
        "mean1": w1[0][0],
        "mean2": w2[0][0],
        "difference": (*snap, *((key, -w) for key, w in w1[0][0])),
    }


def test_joint_covariance_with_shared_trend():
    rows = _rows()
    cov = np.array([[4, 1, 0.5], [1, 9, -1], [0.5, -1, 1]])
    calibrated = np.diag([1, 4, 9])
    result = _temporal_responses(
        rows, source_ids=("base", "trend", "cycle"), formal=cov, calibrated=calibrated
    )
    # Independent Jacobian of C(t)=base+trend*t+cycle*cos(pi*t).
    # The two complete-period means have zero cycle contribution.
    jac = np.array([[1, 1, -1], [1, 1, 0], [1, 2, 0], [0, 0, -1]])
    assert result["rows"] == tuple(rows)
    np.testing.assert_array_equal(result["response"], jac)
    for name, c in (("formal", cov), ("calibrated", calibrated)):
        np.testing.assert_allclose(
            result[name], jac @ c @ jac.T, atol=3e-14, rtol=1e-14
        )
    assert result["formal"][1, 2] != 0
    assert result["response"][-1, 1] == 0


def test_explicit_unknown_and_invalid_identity():
    rows = _rows()
    unknown = np.diag([4.0, np.nan, 1.0])
    result = _temporal_responses(
        rows, source_ids=("base", "trend", "cycle"), formal=unknown, calibrated=None
    )
    assert result["calibrated"] is None
    assert np.isnan(result["formal"][:3, :3]).all()
    np.testing.assert_array_equal(result["formal"][-1], [1, 0, 0, 1])
    # Cross-covariance is explicitly unknown, not an independence default.
    unknown[0, 2] = unknown[2, 0] = np.nan
    result = _temporal_responses(
        rows, source_ids=("base", "trend", "cycle"), formal=unknown, calibrated=None
    )
    assert np.isnan(result["formal"][-1, 0]) and result["formal"][-1, -1] == 1
    for invalid in (
        np.diag([1.0, -1.0, 2.0]),
        np.ones((2, 2)),
        [[4, 2, 0], [1, 9, 0], [0, 0, 1]],
    ):
        with pytest.raises(ValueError):
            _temporal_responses(
                rows,
                source_ids=("base", "trend", "cycle"),
                formal=invalid,
                calibrated=None,
            )
    with pytest.raises(ValueError, match="Undeclared"):
        _temporal_responses(
            rows, source_ids=("base", "cycle"), formal=None, calibrated=None
        )
    with pytest.raises(ValueError, match="factors"):
        _epoch_response_row([1, 2], base_id="base", term_ids=("trend",))


def test_missing_variance_does_not_hide_impossible_known_covariance():
    # Valid pairs, but Var(a - b + c) = 3 - 4 * 0.8 is negative.
    cov = np.diag([1.0, 1.0, 1.0, np.nan])
    cov[0, 1] = cov[1, 0] = cov[1, 2] = cov[2, 1] = 0.8
    with pytest.raises(ValueError):
        _temporal_responses(
            {key: [(key, 1)] for key in "abc"},
            source_ids=("a", "b", "c", "d"),
            formal=cov,
            calibrated=None,
        )
    with pytest.raises(ValueError):
        _temporal_responses(
            {"a": [("a", 1)]},
            source_ids=("a", "b"),
            formal=[[0, 1], [1, np.nan]],
            calibrated=None,
        )
