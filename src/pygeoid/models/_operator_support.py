"""Identify exact coefficient dependencies of supplied sparse operators."""

from collections.abc import Sequence
from fractions import Fraction
from typing import NamedTuple

import numpy as np
from scipy.sparse import csr_matrix, issparse


class _OperatorSupport(NamedTuple):
    output: tuple
    required: tuple
    unavailable: tuple


def _labels(labels):
    if not isinstance(labels, Sequence) or isinstance(labels, (str, bytes)):
        raise ValueError("Expected ordered coefficient labels")
    keys = tuple(labels)
    if any(
        k is None
        or (isinstance(k, str) and not k.strip())
        or (isinstance(k, (float, np.floating)) and not np.isfinite(k))
        for k in keys
    ) or len(set(keys)) != len(keys):
        raise ValueError("Missing or duplicate coefficient label")
    return keys


def _mask(value, n):
    if np.ma.isMaskedArray(value):
        raise ValueError("Explicit unmasked support required")
    a = np.asarray(value)
    if a.dtype.kind != "b" or a.shape != (n,):
        raise ValueError("Expected one boolean per input coefficient")
    return a


def _support_matrix(operator):
    """Retain exactly the nonzero sums of the stored coordinates."""
    entries = operator.tocoo()
    if entries.dtype.kind not in "fiu" or not np.isfinite(entries.data).all():
        raise ValueError("Expected finite real sparse weights")
    if entries.has_canonical_format:
        matrix = entries.astype(bool).tocsr()
        matrix.eliminate_zeros()
        return matrix

    # Converting duplicate coordinates to CSR first can round a small
    # residual to zero or wrap a fixed-width integer sum. Sort once and
    # use exact arithmetic only on the repeated coordinates.
    order = np.lexsort((entries.col, entries.row))
    rows, cols = entries.row[order], entries.col[order]
    values = entries.data[order]
    boundary = np.flatnonzero((np.diff(rows) != 0) | (np.diff(cols) != 0)) + 1
    bounds = np.r_[0, boundary, len(values)]
    present = values != 0
    for group in np.flatnonzero(np.diff(bounds) > 1):
        start, stop = bounds[group : group + 2]
        weights = values[start:stop]
        if values.dtype.kind in "iu":
            total = sum(map(int, weights))
        else:
            total = sum(Fraction(*v.as_integer_ratio()) for v in weights)
        present[start:stop] = False
        present[start] = bool(total)
    return csr_matrix(
        (
            np.ones(np.count_nonzero(present), dtype=bool),
            (rows[present], cols[present]),
        ),
        shape=entries.shape,
    )


def _operator_support(
    operator, *, input_order, output_order, available, requested, retained=None
):
    """Return exact nonzero dependencies for each requested output row.

    The supplied sparse matrix is explicitly ordered by input/output
    coefficient labels. No tolerance replaces nonzero entries by zero.
    Duplicate stored coordinates are summed exactly before testing for zero.
    Available and retained are separate boolean support masks. If retained
    is supplied, a dependency outside that pre-truncation is rejected.
    Unavailable inputs are reported, not filled with zeros.
    """
    inputs, outputs, requested = map(_labels, (input_order, output_order, requested))
    if not issparse(operator) or operator.shape != (len(outputs), len(inputs)):
        raise ValueError("Expected explicitly shaped sparse operator")
    mask = _mask(available, len(inputs))
    keep = None if retained is None else _mask(retained, len(inputs))
    indices = {k: i for i, k in enumerate(outputs)}
    if any(k not in indices for k in requested):
        raise ValueError("Unknown requested output")
    matrix = _support_matrix(operator)
    required, unavailable = [], []
    for key in requested:
        row = indices[key]
        ix = matrix.indices[matrix.indptr[row] : matrix.indptr[row + 1]]
        if keep is not None and np.any(~keep[ix]):
            raise ValueError("Pre-truncation discards nonzero cross-band support")
        required.append(tuple(inputs[i] for i in ix))
        unavailable.append(tuple(inputs[i] for i in ix if not mask[i]))
    return _OperatorSupport(requested, tuple(required), tuple(unavailable))
