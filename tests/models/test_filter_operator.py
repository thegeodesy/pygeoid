import numpy as np
import pytest

from pygeoid.models._filter_operator import _filter_operator


def test_operator():
    a = np.array([[1.0, 0.5], [0.25, 1.0]])
    kw = dict(
        ordering=("C20", "C21"),
        operator_ordering=("C20", "C21"),
        active=[True, True],
        source="synthetic",
        prior_filter=None,
        responses=[[1.0, -2.0], [-1.0, 3.0]],
    )
    y, r, transpose, label = _filter_operator(a, [2.0, 4.0], **kw)
    np.testing.assert_array_equal(y, [4, 4.5])
    np.testing.assert_array_equal(r, a @ kw["responses"])
    v = np.array([-1.0, 2.0])
    assert v @ y == transpose(v) @ np.array([2.0, 4.0])
    assert _filter_operator(a, [3.0, 4.0], **kw)[0][1] != y[1]
    assert label == "synthetic"
    with pytest.raises(ValueError, match="ordering"):
        _filter_operator(a, [2.0, 4.0], **(kw | {"operator_ordering": ("C21", "C20")}))
    with pytest.raises(ValueError, match="filtered"):
        _filter_operator(a, y, **(kw | {"prior_filter": label}))


def test_operator_support_and_signed_response():
    kw = dict(
        ordering=("C20", "C21"),
        operator_ordering=("C20", "C21"),
        active=[True, False],
        source="example",
        prior_filter=None,
        responses=[[2], [0]],
    )
    a = np.array([[-3.0, 0.0], [0.0, 0.0]])
    y, r, transpose, _ = _filter_operator(a, [1, 0], **kw)
    a[0, 0] = 0
    np.testing.assert_array_equal(y, [-3, 0])
    np.testing.assert_array_equal(r, [[-6], [0]])
    np.testing.assert_array_equal(transpose([1, 5]), [-3, 0])
    for invalid in [np.eye(2), np.array([[1j, 0], [0, 0]]), np.ma.masked_all((2, 2))]:
        with pytest.raises((TypeError, ValueError)):
            _filter_operator(invalid, [1, 0], **kw)
    with pytest.raises(ValueError):
        _filter_operator(
            a, [0, 0], **(kw | {"active": [False, False], "responses": [[0], [0]]})
        )
