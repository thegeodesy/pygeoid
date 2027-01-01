"""Explicit null constraints in the existing monthly response covariance."""

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.estimation._monthly_responses import _monthly_responses
from pygeoid.models import GravityModel
from pygeoid.models._monthly_mean import _monthly_mean


def model():
    return GravityModel(
        name="synthetic",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics([1, 0, 0], [0, 0, 0]),
    )


def test_induced_covariance_and_weighted_mean_nullspace():
    m = model()
    # Three contributors, an explicit gap and one observed month outside
    # the reference. Binary-exact weights allow an exact response null.
    ids = ("jan", "gap", "mar", "apr", "may")
    reference = _monthly_mean(
        [("jan", m, 1), ("gap", None, 0), ("mar", m, 1), ("apr", m, 2), ("may", m, 0)],
        gap_policy="skip",
        include_outside=True,
    )
    w = np.array([0.25, 0.25, 0.5, 0.0])
    np.testing.assert_array_equal(reference[1], w)

    # Two selected dimensionless coefficients, eight individually labelled
    # month/coeff sources and one common calibration. The common mode is
    # large, unequal in sign between coefficient channels, and unchanged
    # across observed months. No covariance is inferred for it.
    sources = tuple(f"month{i}-coefficient{j}" for i in range(4) for j in range(2)) + (
        "cal",
    )
    a = np.column_stack((np.eye(8), np.tile([2.0**40, -(2.0**39)], 4))).reshape(4, 2, 9)
    responses = {
        key: np.vstack([arr, np.zeros((1, 9))])
        for key, arr in zip(reference[0], a, strict=True)
    }
    responses["gap"] = None
    cov = np.diag([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 25.0])
    # Explicit source correlation spanning two months; calibration also
    # correlates with one month. All declared covariance remains positive
    # definite (small cross terms relative to the diagonal).
    cov[0, 3] = cov[3, 0] = 0.2
    cov[2, 8] = cov[8, 2] = 0.25
    result = _monthly_responses(reference, responses, [0, 1], cov, sources=sources)

    # Direct full linear map from raw month/coeff values. Kronecker
    # products make the two weighted reference constraints explicit in
    # month-major coefficient ordering; gap is absent from this matrix.
    d = np.eye(4) - w[None, :]
    transform = np.kron(d, np.eye(2))
    weighted = np.kron(w[None, :], np.eye(2))
    independent = a.reshape(8, 9)
    expected_response = transform @ independent
    expected_cov = expected_response @ cov @ expected_response.T
    expected_ref = weighted @ independent
    expected_ref_cov = expected_ref @ cov @ expected_ref.T
    active = [0, 1, 4, 5, 6, 7, 8, 9]
    missing = [2, 3]
    actual = result["residual_covariance"][np.ix_(active, active)]
    assert result["ids"] == ids and result["sources"] == sources
    np.testing.assert_array_equal(result["missing"], [False, True, False, False, False])
    assert np.isnan(result["residual_response"][1]).all()
    assert np.isnan(result["residual_covariance"][missing]).all()
    assert np.isnan(result["residual_covariance"][:, missing]).all()
    np.testing.assert_array_equal(
        result["residual_response"][~result["missing"]].reshape(8, 9),
        expected_response,
    )
    np.testing.assert_array_equal(result["reference_response"], expected_ref)
    np.testing.assert_array_equal(expected_response[:, -1], 0.0)
    np.testing.assert_array_equal(
        result["residual_response"][~result["missing"], :, -1], 0.0
    )
    assert np.any(result["residual_response"][-1] != 0)

    # Covariance factorisation and short matrix products add rounding;
    # compare against direct matrix multiplication to 128 eps times scale.
    eps = 128 * np.finfo(float).eps
    np.testing.assert_allclose(
        actual, expected_cov, atol=eps * np.max(abs(expected_cov)), rtol=eps
    )
    np.testing.assert_allclose(
        result["reference_covariance"], expected_ref_cov, atol=0, rtol=eps
    )
    # Independent raw month modes for a given coefficient have zero raw
    # cross-month covariance (omit calibration); subtraction induces it.
    private = independent[:, :8]
    raw = private @ cov[:8, :8] @ private.T
    assert raw[0, 4] == 0 and actual[0, 4] < 0

    # Weighted residuals are identically zero in each selected channel:
    # the covariance has two exact mathematical null vectors. Numerical
    # rank uses an explicit spectral-norm-scaled binary64 roundoff limit.
    np.testing.assert_array_equal(weighted @ expected_response, 0.0)
    tolerance = eps * np.linalg.norm(actual, ord=2)
    np.testing.assert_allclose(weighted @ actual, 0.0, atol=tolerance, rtol=0)
    np.testing.assert_allclose(actual @ weighted.T, 0.0, atol=tolerance, rtol=0)
    assert np.linalg.matrix_rank(actual, tol=tolerance) == 6

    # Removing all covariance of the cancelled common calibration must
    # change reference covariance, never the residual covariance.
    without = cov.copy()
    without[-1, :] = without[:, -1] = 0.0
    comparison = _monthly_responses(
        reference, responses, [0, 1], without, sources=sources
    )
    np.testing.assert_allclose(
        comparison["residual_covariance"][np.ix_(active, active)],
        actual,
        atol=tolerance,
        rtol=eps,
    )
    assert (
        comparison["reference_covariance"][0, 0] < result["reference_covariance"][0, 0]
    )


def test_single_reference_constraint_and_invalid_covariance():
    m = model()
    reference = _monthly_mean(
        [("ref", m, 1), ("gap", None, 0), ("outside", m, 0)],
        gap_policy="skip",
        include_outside=True,
    )
    responses = {"ref": [[1.0, 0.0]], "gap": None, "outside": [[0.0, 1.0]]}
    options = dict(indices=[0], sources=("r", "o"))
    result = _monthly_responses(
        reference, responses, source_covariance=[[1.0, 0.5], [0.5, 4.0]], **options
    )
    np.testing.assert_array_equal(result["residual_response"][0], [[0.0, 0.0]])
    active = result["residual_covariance"][np.ix_([0, 2], [0, 2])]
    np.testing.assert_allclose(active, [[0.0, 0.0], [0.0, 4.0]], atol=2e-14, rtol=0)
    assert np.linalg.matrix_rank(active) == 1
    assert np.isnan(result["residual_covariance"][1]).all()
    for invalid in (
        [[1.0, 2.0], [2.0, 1.0]],  # indefinite source covariance
        [[1.0, np.nan], [np.nan, 4.0]],  # unknown is not independent
        [[1.0, 0.5], [0.2, 4.0]],  # inconsistent cross covariance
    ):
        with pytest.raises(ValueError):
            _monthly_responses(
                reference, responses, source_covariance=invalid, **options
            )
    with pytest.raises(ValueError):
        _monthly_responses(
            reference,
            responses | {"outside": None},
            source_covariance=np.eye(2),
            **options,
        )
