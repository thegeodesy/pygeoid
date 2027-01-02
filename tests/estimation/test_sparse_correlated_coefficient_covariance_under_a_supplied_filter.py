import numpy as np
import pytest
from scipy.sparse import coo_matrix, csr_matrix

from pygeoid.estimation._operator_covariance import _operator_covariance

KEYS = (("C", 0, 0), ("C", 2, 0), ("C", 2, 1), ("S", 2, 1))
A = np.array([[1, -1, 0, 0], [0, 3, -2, 0], [0, 0, 2, 4], [0, 0, 0, 0]])
F = np.array([[2, 1], [2, -1], [3, 4], [-1, 2]])
OPTIONS = dict(
    input_order=KEYS,
    output_order=KEYS,
    factor_order=KEYS[::-1],
    mode_ids=("common", "other"),
    requested=(KEYS[2], KEYS[0]),
    other_requested=(KEYS[1], KEYS[3], KEYS[0]),
    source="synthetic",
)


def test_selected_covariance_independent_dense_reference():
    result = _operator_covariance(csr_matrix(A), csr_matrix(F[::-1]), **OPTIONS)
    # Integer fixture: exact arithmetic in binary64, no tolerance needed.
    left = (A @ F)[[2, 0]]
    right = (A @ F)[[1, 3, 0]]
    np.testing.assert_array_equal(result.row_responses.toarray(), left)
    np.testing.assert_array_equal(result.column_responses.toarray(), right)
    np.testing.assert_array_equal(result.covariance.toarray(), left @ right.T)
    assert result.row_responses.toarray()[1, 0] == 0
    assert result.source == "synthetic"
    assert result.row_order == OPTIONS["requested"]
    assert result.column_order == OPTIONS["other_requested"]
    assert result.mode_ids == OPTIONS["mode_ids"]
    # Independent coefficient marginals would destroy cancellation.
    marginals = A @ np.diag(np.diag(F @ F.T)) @ A.T
    assert marginals[0, 0] != (A @ F @ F.T @ A.T)[0, 0]


def test_unknown_only_outside_selected_dependency():
    # Last input is entirely unknown, not a declared zero.
    options = OPTIONS | dict(
        factor_order=KEYS[:3], requested=(KEYS[0],), other_requested=None
    )
    result = _operator_covariance(csr_matrix(A), csr_matrix(F[:3]), **options)
    np.testing.assert_array_equal(result.covariance.toarray(), [[4]])
    with pytest.raises(ValueError, match="Unknown required"):
        _operator_covariance(
            csr_matrix(A), csr_matrix(F[:3]), **(options | {"requested": (KEYS[2],)})
        )
    # A structurally zero row needs no input at all.
    result = _operator_covariance(
        csr_matrix(A),
        csr_matrix((0, 2)),
        **(options | {"factor_order": (), "requested": (KEYS[3],)}),
    )
    np.testing.assert_array_equal(result.covariance.toarray(), [[0]])


@pytest.mark.parametrize(
    "change",
    [
        {"factor_order": (KEYS[0],) * 4},
        {"requested": (KEYS[0], KEYS[0])},
        {"mode_ids": ("a", "a")},
        {"source": ""},
        {"other_requested": (("C", 9, 0),)},
    ],
)
def test_invalid_labels(change):
    with pytest.raises(ValueError):
        _operator_covariance(csr_matrix(A), csr_matrix(F[::-1]), **(OPTIONS | change))


def test_invalid_sparse_weights():
    dup = coo_matrix(([1.0, -1.0], ([0, 0], [0, 0])), shape=A.shape)
    with pytest.raises(ValueError, match="Duplicate"):
        _operator_covariance(dup, csr_matrix(F[::-1]), **OPTIONS)
    bad = csr_matrix(F[::-1].astype(float))
    bad.data[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        _operator_covariance(csr_matrix(A), bad, **OPTIONS)


def test_large_sparse_selected_output():
    n = 10000
    keys = tuple(("C", i, 0) for i in range(n))
    ix = np.arange(n)
    a = csr_matrix((np.ones(n), (ix, ix)), shape=(n, n))
    f = csr_matrix(([2.0, -3.0], ([0, n - 1], [0, 0])), shape=(n, 1))
    result = _operator_covariance(
        a,
        f,
        input_order=keys,
        output_order=keys,
        factor_order=keys,
        mode_ids=("common",),
        source="large",
        requested=(keys[-1], keys[0]),
    )
    np.testing.assert_array_equal(result.covariance.toarray(), [[9, -6], [-6, 4]])


@pytest.mark.parametrize("scale", [1.0, 1e-200])
def test_reject_overly_small_factor_or_covariance_products(scale):
    options = OPTIONS | dict(requested=(KEYS[0],), other_requested=None)
    with pytest.raises(ValueError):
        _operator_covariance(
            csr_matrix(scale * A), csr_matrix(1e-200 * F[::-1]), **options
        )


def test_conversion_cannot_erase_unknown_dependency():
    if np.finfo(np.longdouble).tiny == np.finfo(float).tiny:
        pytest.skip("No extended exponent range")
    a = A.astype(np.longdouble)
    a[0, 3] = np.finfo(np.longdouble).tiny
    options = OPTIONS | dict(
        factor_order=KEYS[:3], requested=(KEYS[0],), other_requested=None
    )
    with pytest.raises(ValueError):
        _operator_covariance(csr_matrix(a), csr_matrix(F[:3]), **options)
