import numpy as np
import pytest

from pygeoid.models._filter_operator import _filter_operator


def test_dense_covariance():
    A = np.array([[1, 2, 0], [0, 1, -1], [3, 0, 1]])
    # Shared source columns are reordered deliberately before applying A.
    R = np.array([[2, -1], [1, 3], [-2, 2]])
    C = R @ R.T
    x = np.array([1.0, 2.0, 3.0])
    keys = ("C00", "C20", "S21")
    kw = dict(
        ordering=keys,
        operator_ordering=keys,
        active=[True] * 3,
        source="synthetic",
        prior_filter=None,
        responses=R[:, ::-1],
    )
    y, response, transpose, _ = _filter_operator(A, x, **kw)
    np.testing.assert_array_equal(response, A @ R[:, ::-1])
    np.testing.assert_array_equal(response @ response.T, A @ C @ A.T)
    assert not np.array_equal(np.diag(A @ C @ A.T), (A**2) @ np.diag(C))
    v = np.array([-1, 2, -3])
    assert v @ y == transpose(v) @ x
    for labels in (("C00", "C00", "S21"), ("C00", None, "S21")):
        with pytest.raises(ValueError):
            _filter_operator(
                A, x, **(kw | {"ordering": labels, "operator_ordering": labels})
            )
