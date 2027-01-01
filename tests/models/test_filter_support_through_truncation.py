import numpy as np
import pytest
from scipy.sparse import coo_matrix, csr_matrix

from pygeoid.models._operator_support import _operator_support


def test_cross_band_and_exact_zero():
    labels = (("C", 0, 0), ("C", 1, 0), ("C", 2, 0))
    a = csr_matrix([[1.0, 0.0, 1e-300], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]])
    r = _operator_support(
        a,
        input_order=labels,
        output_order=labels,
        requested=labels[:2],
        available=[True, False, False],
    )
    assert r.required == ((labels[0], labels[2]), (labels[1],))
    assert r.unavailable == ((labels[2],), (labels[1],))
    with pytest.raises(ValueError, match="cross-band"):
        _operator_support(
            a,
            input_order=labels,
            output_order=labels,
            requested=labels[:2],
            available=[True] * 3,
            retained=[True, True, False],
        )
    a[0, 2] = 0
    r = _operator_support(
        a,
        input_order=labels,
        output_order=labels,
        requested=labels[:2],
        available=[True] * 3,
        retained=[True, True, False],
    )
    assert r.required == ((labels[0],), (labels[1],))
    assert r.unavailable == ((), ())


def test_duplicate_coordinate_cancellation_and_unknown_order():
    a = coo_matrix(([1.0, -1.0, 2.0], ([0, 0, 1], [1, 1, 0])), shape=(2, 2))
    kw = dict(
        input_order=("x", "y"),
        output_order=("s", "t"),
        requested=("t", "s"),
        available=[True, False],
    )
    r = _operator_support(a, **kw)
    assert r.required == (("x",), ())
    assert r.unavailable == ((), ())
    with pytest.raises(ValueError):
        _operator_support(a, **(kw | dict(requested=("bad",))))
    with pytest.raises(ValueError):
        _operator_support(
            a, **(kw | dict(available=np.ma.array([True, False], mask=True)))
        )


@pytest.mark.parametrize(
    "weights",
    [
        np.array([128, 128], dtype=np.uint8),
        np.array([2**63, 2**63], dtype=np.uint64),
        np.array([1e16, 1, -1e16]),
    ],
)
def test_nonzero_duplicate_sum_keeps_required_support(weights):
    indices = np.zeros(len(weights), dtype=int)
    matrix = coo_matrix((weights, (indices, indices)), shape=(1, 1))
    kw = dict(
        input_order=("x",), output_order=("y",), available=[False], requested=("y",)
    )
    assert _operator_support(matrix, **kw).unavailable == (("x",),)
    with pytest.raises(ValueError, match="cross-band"):
        _operator_support(matrix, **kw, retained=[False])


@pytest.mark.parametrize("form", ["dok", "lil", "csr", "dia", "coo"])
def test_support_for_sparse_storage_formats(form):
    matrix = csr_matrix([[1, 0], [0, 0]]).asformat(form)
    result = _operator_support(
        matrix,
        input_order=("x", "y"),
        output_order=("s", "t"),
        available=[True, True],
        requested=("t", "s"),
    )
    assert result.required == ((), ("x",))
