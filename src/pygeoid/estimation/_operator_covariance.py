"""Selected covariance of supplied anisotropic harmonic filters."""

from collections.abc import Mapping, Set
from typing import NamedTuple

import numpy as np
from scipy.sparse import csr_matrix, issparse

from pygeoid.models._operator_support import _operator_support

from ._filter_transpose import _labels


class _OperatorCovariance(NamedTuple):
    source: str
    row_order: tuple
    column_order: tuple
    mode_ids: tuple
    row_responses: csr_matrix
    column_responses: csr_matrix
    covariance: csr_matrix


def _sparse_weights(value, shape):
    if not issparse(value) or value.shape != shape:
        raise ValueError("Expected explicitly shaped sparse weights")
    coo = value.tocoo()
    if coo.dtype.kind not in "fiu" or not np.isfinite(coo.data).all():
        raise ValueError("Expected finite real sparse weights")
    # Require a unique stored value for each coordinate, avoiding rounded
    # duplicate sums that can change exact dependency support.
    with np.errstate(over="ignore", under="ignore"):
        weights = coo.data.astype(float)
    if not np.isfinite(weights).all() or np.any((coo.data != 0) & (weights == 0)):
        raise ValueError("Unrepresentable sparse weights")
    matrix = csr_matrix((weights, (coo.row, coo.col)), shape=shape)
    if matrix.nnz != coo.nnz:
        raise ValueError("Duplicate sparse coordinates")
    matrix.eliminate_zeros()
    return matrix


def _product(left, right):
    """Reject products that silently lose nonzero sparse dependencies."""
    if left.nnz and right.nnz:
        a, b = np.abs(left.data), np.abs(right.data)
        if float(a.min()) * float(b.min()) == 0:
            # Check only joined coordinates when the global minimum is
            # too small. Unrelated tiny entries may be outside the block.
            x = np.full(left.shape[1], np.inf)
            y = np.full(right.shape[0], np.inf)
            np.minimum.at(x, left.tocoo().col, a)
            np.minimum.at(y, right.tocoo().row, b)
            with np.errstate(under="ignore", over="ignore"):
                if np.any(x * y == 0):
                    raise ValueError("Unrepresentable sparse product")
    result = (left @ right).tocsr()
    result.eliminate_zeros()
    return result


def _operator_covariance(
    operator,
    factors,
    *,
    input_order,
    output_order,
    factor_order,
    mode_ids,
    requested,
    source,
    other_requested=None,
):
    """Propagate signed dimensionless factors through a sparse filter.

    Parameters
    ----------
    operator : sparse matrix
        Dimensionless anisotropic operator with explicitly labelled axes.
    factors : sparse matrix
        Signed coefficient responses to declared orthonormal unit-variance
        source directions. Correlated coefficient errors share columns.
        Supply separate factors for formal and calibrated assumptions.
    input_order, output_order, factor_order : iterable of tuple
        Ordered harmonic keys (kind, degree, order). Missing factor rows
        are unknown, not zero. A declared sparse row with no entries is
        an exact zero response.
    mode_ids : iterable of str
        Unique source-direction identities in factor column order.
    requested, other_requested : iterable of tuple
        Selected output rows and columns, in the desired order. If the
        latter is omitted, return the covariance of the selected rows.
    source : str
        Supplied filter identity, with no provider inferred.

    Returns
    -------
    _OperatorCovariance
        Labelled selected signed factors and sparse covariance block.
        All values are dimensionless (covariance in squared coefficients).

    Raises
    ------
    ValueError
        For invalid labels, unknown required factor rows, duplicate sparse
        coordinates or incompatible dimensions.

    Notes
    -----
    For a filter A and signed factor F, covariance is (AF)(AF).T.
    Compute only selected rows and their cross-product; no dense square
    operator or full coefficient covariance is constructed. Unknown inputs
    outside the exact nonzero dependencies have no effect.

    Examples
    --------
    >>> keys = (("C", 2, 0), ("C", 2, 1))
    >>> result = _operator_covariance(
    ...     csr_matrix([[1, -1], [0, 2]]), csr_matrix([[3], [3]]),
    ...     input_order=keys, output_order=keys, factor_order=keys,
    ...     mode_ids=["shared"], requested=keys, source="example")
    >>> result.covariance.toarray().tolist()
    [[0.0, 0.0], [0.0, 36.0]]
    """
    inputs, outputs, known, rows = map(
        _labels, (input_order, output_order, factor_order, requested)
    )
    columns = rows if other_requested is None else _labels(other_requested)
    if isinstance(mode_ids, (str, bytes, Mapping, Set)) or np.ma.is_masked(mode_ids):
        raise ValueError("Expected ordered mode identities")
    ids = tuple(mode_ids)
    if (
        not inputs
        or not outputs
        or not ids
        or any(not isinstance(key, str) or not key.strip() for key in ids)
        or len(set(ids)) != len(ids)
        or not set(known) <= set(inputs)
        or not isinstance(source, str)
        or not source.strip()
    ):
        raise ValueError("Invalid factor or operator identity")
    matrix = _sparse_weights(operator, (len(outputs), len(inputs)))
    response = _sparse_weights(factors, (len(known), len(ids)))
    positions = {key: i for i, key in enumerate(inputs)}
    known_set = set(known)
    available = [key in known_set for key in inputs]
    selection = tuple(dict.fromkeys((*rows, *columns)))
    support = _operator_support(
        matrix,
        input_order=inputs,
        output_order=outputs,
        requested=selection,
        available=available,
    )
    if any(support.unavailable):
        raise ValueError("Unknown required factor row")
    index = {key: i for i, key in enumerate(outputs)}
    indices = [positions[key] for key in known]

    def selected(keys):
        # Dependency validation above permits omitting unavailable columns.
        return _product(matrix[[index[key] for key in keys], :][:, indices], response)

    with np.errstate(over="raise", invalid="raise"):
        left = selected(rows)
        right = left if columns == rows else selected(columns)
        covariance = _product(left, right.T)
    if not all(np.isfinite(x.data).all() for x in (left, right, covariance)):
        raise ValueError("Unrepresentable filter covariance")
    return _OperatorCovariance(source, rows, columns, ids, left, right, covariance)
