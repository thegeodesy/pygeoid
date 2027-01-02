import numpy as np
import pytest
from scipy.sparse import csr_matrix

from pygeoid.estimation._operator_cross_covariance import _operator_cross_covariance

KEYS = (("C", 0, 0), ("C", 2, 0), ("C", 2, 1), ("S", 2, 1))
A = np.array([[1, -1, 0, 0], [0, 3, -2, 0], [0, 0, 2, 4], [0, 0, 0, 0]])
B = np.array([[2, 0, 1, 0], [0, -2, 0, 1], [0, 0, 0, 0], [1, 1, 0, 0]])
F = np.array([[2, 1], [2, -1], [3, 4], [-1, 2]])


def run(a=A, b=B, f=F, **changes):
    kw = dict(
        left_input_order=KEYS,
        right_input_order=KEYS,
        left_output_order=KEYS,
        right_output_order=KEYS,
        factor_order=KEYS,
        mode_ids=("shared", "other"),
        requested=(KEYS[2], KEYS[0]),
        other_requested=(KEYS[1], KEYS[2], KEYS[0]),
        left_source="A",
        right_source="B",
    )
    return _operator_cross_covariance(
        csr_matrix(a), csr_matrix(b), csr_matrix(f), **(kw | changes)
    )


def test_distinct_operator_bilinear_product_and_permutation():
    # Independent dense bilinear product; all integer operations exactly
    # representable in binary64. No tolerance or coefficient covariance fit.
    left = (A @ F)[[2, 0]]
    right = (B @ F)[[1, 2, 0]]
    expected = A[[2, 0]] @ (F @ F.T) @ B[[1, 2, 0]].T
    result = run()
    np.testing.assert_array_equal(result.row_responses.toarray(), left)
    np.testing.assert_array_equal(result.column_responses.toarray(), right)
    np.testing.assert_array_equal(result.covariance.toarray(), expected)
    assert result.left_source == "A" and result.right_source == "B"
    assert result.mode_ids == ("shared", "other")
    assert result.row_order == (KEYS[2], KEYS[0])
    assert result.column_order == (KEYS[1], KEYS[2], KEYS[0])
    assert result.covariance.shape == (2, 3)
    pi = [3, 0, 1, 2]
    po = [2, 1, 3, 0]
    permuted = run(
        A[:, pi],
        B[po][:, ::-1],
        F[::-1],
        left_input_order=tuple(KEYS[i] for i in pi),
        right_input_order=KEYS[::-1],
        right_output_order=tuple(KEYS[i] for i in po),
        factor_order=KEYS[::-1],
    )
    np.testing.assert_array_equal(permuted.covariance.toarray(), expected)
    swapped = run(B, A, requested=result.column_order, other_requested=result.row_order)
    np.testing.assert_array_equal(swapped.covariance.toarray(), expected.T)


def test_unknown_support_zero_boundary_and_different_input_sets():
    # Missing S21 is not known zero; safe only if neither selected row uses it.
    r = run(
        f=F[:3], factor_order=KEYS[:3], requested=(KEYS[0],), other_requested=(KEYS[0],)
    )
    np.testing.assert_array_equal(r.covariance.toarray(), [[12]])
    with pytest.raises(ValueError, match="Unknown required"):
        run(
            f=F[:3],
            factor_order=KEYS[:3],
            requested=(KEYS[0],),
            other_requested=(KEYS[1],),
        )
    with pytest.raises(ValueError, match="Unknown requested"):
        run(other_requested=(("C", 9, 0),))
    r = run(
        f=np.empty((0, 2)),
        factor_order=(),
        requested=(KEYS[3],),
        other_requested=(KEYS[2],),
    )
    np.testing.assert_array_equal(r.covariance.toarray(), [[0]])
    subset = run(a=A[:, :3], left_input_order=KEYS[:3], requested=(KEYS[0],))
    original = run(requested=(KEYS[0],))
    np.testing.assert_array_equal(
        subset.covariance.toarray(), original.covariance.toarray()
    )
    with pytest.raises(ValueError, match="absent"):
        run(
            a=A[:, :3],
            b=B[:, :3],
            left_input_order=KEYS[:3],
            right_input_order=KEYS[:3],
        )
