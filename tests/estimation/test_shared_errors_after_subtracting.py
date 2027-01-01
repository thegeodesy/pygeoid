from datetime import datetime

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.estimation._monthly_responses import _monthly_responses
from pygeoid.models import GravityModel
from pygeoid.models._reference_period import _reference_period


def test_monthly_reference_modes():
    m = GravityModel(
        name="X",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics([1, 0, 0], [0, 0, 0]),
    )
    jan, feb, mar, apr, may = (datetime(2020, i, 1) for i in range(1, 6))
    rows = [
        ("a", m, jan, feb),
        ("gap", None, feb, mar),
        ("b", m, mar, apr),
        ("outside", m, apr, may),
    ]
    reference, _, _ = _reference_period(
        rows,
        start=datetime(2020, 1, 16),
        end=apr,
        weighting="duration",
        gap_policy="skip",
    )
    a = np.array([[3, 1], [5, -2], [1, 8.0]])
    b = np.array([[2, 4], [-1, -2], [1, 8.0]])
    c = np.array([[0, -4], [8, -2], [1, 8.0]])
    cov = np.array([[4.0, 1.0], [1.0, 2.0]])
    responses = dict(a=a, b=b, outside=c, gap=None)
    result = _monthly_responses(
        reference, responses, [1, 2], cov, sources=("x", "shared")
    )
    # Independently count 16 and 31 civil days. The gap has no response,
    # outside month has zero reference weight but a nonzero residual.
    w = np.array([16 / 47, 31 / 47, 0])
    x = np.stack([a[1:], b[1:], c[1:]])
    ref = np.einsum("i,ijk->jk", w, x)
    r = np.einsum("ij,jkl->ikl", np.eye(3) - w, x).reshape(6, 2)
    np.testing.assert_allclose(
        result["reference_covariance"], ref @ cov @ ref.T, rtol=2e-14, atol=2e-14
    )
    keep = [0, 1, 4, 5, 6, 7]
    np.testing.assert_allclose(
        result["residual_covariance"][np.ix_(keep, keep)],
        r @ cov @ r.T,
        rtol=2e-14,
        atol=2e-14,
    )
    assert result["ids"] == ("a", "gap", "b", "outside")
    assert np.isnan(result["residual_covariance"][2:4]).all()
    np.testing.assert_array_equal(result["residual_response"][[0, 2, 3], :, 1], 0)
    assert np.any(result["residual_response"][3] != 0)
    with pytest.raises(ValueError):
        _monthly_responses(
            reference, responses | {"gap": a}, [1], cov, sources=("x", "shared")
        )
    with pytest.raises(ValueError):
        _monthly_responses(reference, responses, [3], cov, sources=("x", "shared"))


def test_signed_cancellation_and_underflow():
    from pygeoid.models._monthly_mean import _monthly_mean

    m = GravityModel(
        name="X",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics([1], [0]),
    )
    reference = _monthly_mean([(key, m, 1) for key in "abc"], gap_policy="reject")
    kw = dict(indices=[0], source_covariance=[[1]], sources=("x",))
    response = {"a": [[1e16]], "b": [[-1e16]], "c": [[1.0]]}
    result = _monthly_responses(reference, response, **kw)
    assert result["reference_response"][0, 0] == 1 / 3
    assert result["reference_covariance"][0, 0] == (1 / 3) ** 2
    with pytest.raises(ValueError, match="Unrepresentable"):
        _monthly_responses(reference, dict.fromkeys("abc", [[1e-200]]), **kw)
