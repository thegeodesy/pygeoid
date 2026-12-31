"""Small explicitly ordered coefficient-space filter operators."""

import numpy as np
from scipy.sparse.linalg import aslinearoperator


def _filter_operator(
    matrix,
    values,
    *,
    ordering,
    operator_ordering,
    active,
    source,
    prior_filter,
    responses,
):
    """Apply a caller-supplied small linear operator to values and responses.

    Return values, signed response columns, transpose operation and source.
    No provider is inferred from the matrix.
    """
    if prior_filter is not None:
        raise ValueError("Already filtered")
    raw = values, matrix, responses
    if np.ma.is_masked(active) or any(
        hasattr(v, "units")
        or np.ma.is_masked(v)
        or np.asarray(v).dtype.kind not in "fiu"
        for v in raw
    ):
        raise ValueError("Expected real magnitudes with explicit support")
    x, a, response = (np.asarray(v, dtype=float) for v in raw)
    mask = np.asarray(active)
    if any(
        isinstance(v, (str, bytes, set, frozenset, dict))
        for v in (ordering, operator_ordering)
    ):
        raise ValueError("Expected explicit coefficient ordering")
    keys = tuple(ordering)
    if (
        not isinstance(source, str)
        or not source.strip()
        or keys != tuple(operator_ordering)
        or len(set(keys)) != len(keys)
        or any(
            k is None
            or (isinstance(k, str) and not k.strip())
            or (isinstance(k, (float, np.floating)) and not np.isfinite(k))
            for k in keys
        )
    ):
        raise ValueError("Missing source or incompatible coefficient ordering")
    if (
        x.ndim != 1
        or len(x) != len(keys)
        or x.size > 1024
        or a.shape != (x.size, x.size)
        or mask.shape != x.shape
        or mask.dtype != bool
        or not mask.any()
        or response.ndim != 2
        or response.shape[0] != x.size
    ):
        raise ValueError("Invalid small operator support")
    if (
        not all(np.isfinite(v).all() for v in (x, a, response))
        or np.any(x[~mask])
        or np.any(response[~mask])
        or np.any(a[~mask, :])
        or np.any(a[:, ~mask])
    ):
        raise ValueError("Nonfinite or unavailable mode")
    op = aslinearoperator(a.copy())
    return op.matvec(x), op.matmat(response), op.rmatvec, source
