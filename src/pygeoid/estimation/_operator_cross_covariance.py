"""Selected cross-covariance for two supplied sparse harmonic operators."""

from collections.abc import Mapping, Set
from typing import NamedTuple

import numpy as np
from scipy.sparse import csr_matrix

from ._filter_transpose import _labels
from ._operator_covariance import _operator_covariance, _product, _sparse_weights


class _OperatorCrossCovariance(NamedTuple):
    left_source: str
    right_source: str
    row_order: tuple
    column_order: tuple
    mode_ids: tuple[str, ...]
    row_responses: csr_matrix
    column_responses: csr_matrix
    covariance: csr_matrix


def _operator_cross_covariance(
    left,
    right,
    factors,
    *,
    left_input_order,
    right_input_order,
    left_output_order,
    right_output_order,
    factor_order,
    mode_ids,
    requested,
    other_requested,
    left_source,
    right_source,
):
    """Propagate common signed factors to two selected filter outputs.

    Parameters
    ----------
    left, right : sparse matrix
        Supplied dimensionless harmonic operators in their own ordering.
    factors : sparse matrix
        Common signed dimensionless coefficient responses to orthonormal
        unit-variance directions. Omitted factor rows are unknown; a
        declared empty sparse row is a known zero.
    left_input_order, right_input_order : iterable of tuple
        Input harmonic keys (kind, degree, order) for each operator.
        Order and subsets may differ.
    left_output_order, right_output_order : iterable of tuple
        Output harmonic keys of their respective operators.
    factor_order : iterable of tuple
        Ordered factor rows, in the union of the two input orders.
    mode_ids : iterable of str
        Common direction identities in factor column order.
    requested, other_requested : iterable of tuple
        Output rows of the left and right operators, respectively, in
        requested order.
    left_source, right_source : str
        Explicit filter identities; no provider is inferred.

    Returns
    -------
    _OperatorCrossCovariance
        Both source identities, ordered selected responses, and sparse
        rectangular cross-covariance in squared dimensionless coefficients.

    Notes
    -----
    The selected block is (A F)(B F).T with matching factor columns.
    Only selected responses are calculated; neither full nor same-filter
    square covariance is required. The existing operator covariance
    primitive checks exact dependency support independently for each
    operator. Missing input factors outside selected dependencies do not
    contribute; missing required factors are rejected, not zero-filled.

    Examples
    --------
    >>> keys = (("C", 2, 0), ("C", 2, 1))
    >>> r = _operator_cross_covariance(
    ...     csr_matrix([[1, -1], [0, 2]]), csr_matrix([[2, 0], [1, 1]]),
    ...     csr_matrix([[3], [1]]), left_input_order=keys,
    ...     right_input_order=keys, left_output_order=keys,
    ...     right_output_order=keys, factor_order=keys, mode_ids=["common"],
    ...     requested=keys[:1], other_requested=keys, left_source="A",
    ...     right_source="B")
    >>> r.covariance.toarray().tolist()
    [[12.0, 8.0]]
    """
    li, ri, known = map(_labels, (left_input_order, right_input_order, factor_order))
    if not set(known) <= (set(li) | set(ri)):
        raise ValueError("Factor coordinate absent from both operators")
    if isinstance(mode_ids, (str, bytes, Mapping, Set)) or np.ma.is_masked(mode_ids):
        raise ValueError("Expected ordered mode identities")
    ids = tuple(mode_ids)
    response = _sparse_weights(factors, (len(known), len(ids)))

    def selected(operator, inputs, outputs, keys, source):
        # Select factor rows before passing to the existing primitive. Its
        # empty second selection requests no same-operator covariance.
        present = set(inputs)
        indices = [i for i, k in enumerate(known) if k in present]
        return _operator_covariance(
            operator,
            response[indices, :],
            input_order=inputs,
            output_order=outputs,
            factor_order=tuple(known[i] for i in indices),
            mode_ids=ids,
            requested=keys,
            other_requested=(),
            source=source,
        )

    a = selected(left, li, left_output_order, requested, left_source)
    b = selected(right, ri, right_output_order, other_requested, right_source)
    with np.errstate(over="raise", invalid="raise"):
        cross = _product(a.row_responses, b.row_responses.T)
    if not np.isfinite(cross.data).all():
        raise ValueError("Unrepresentable filter cross-covariance")
    return _OperatorCrossCovariance(
        a.source,
        b.source,
        a.row_order,
        b.row_order,
        ids,
        a.row_responses,
        b.row_responses,
        cross,
    )
