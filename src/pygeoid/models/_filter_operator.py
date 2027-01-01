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


def _harmonic_operator(
    model, matrix, *, ordering, source, prior_filter, modes, complete
):
    """Apply the small ordered operator to active harmonic entries and modes."""
    from collections.abc import Mapping
    from dataclasses import replace

    from thegeodesy.numerics import Harmonics, harmonic_index

    if (
        complete is not True
        or model.source
        and any("omitted" in n.lower() for n in model.source.notes)
    ):
        raise ValueError("Complete explicit model required")
    if isinstance(ordering, (set, frozenset, Mapping)) or np.ma.is_masked(ordering):
        raise ValueError("Require ordered harmonic keys")
    keys = tuple(ordering)
    expected = {
        (k, n, m)
        for n in range(model.first_degree, model.degree + 1)
        for m in range(n + 1)
        for k in (("C",) if m == 0 else ("C", "S"))
    }
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("Incompatible harmonic ordering")
    if not isinstance(modes, Mapping) or any(
        not isinstance(k, str) or not k.strip() for k in modes
    ):
        raise ValueError("Expected labelled modes")
    start = harmonic_index(model.first_degree, 0)
    if any(
        not isinstance(h, Harmonics)
        or h.degree != model.degree
        or h.cosine[:start].any()
        or h.sine[:start].any()
        for h in modes.values()
    ):
        raise ValueError("Incompatible mode support")

    def packed(h):
        return np.array(
            [
                (h.cosine if k == "C" else h.sine)[harmonic_index(n, m)]
                for k, n, m in keys
            ]
        )

    x = packed(model.coefficients)
    r = (
        np.column_stack([packed(h) for h in modes.values()])
        if modes
        else np.empty((len(keys), 0))
    )
    y, a, _, identity = _filter_operator(
        matrix,
        x,
        ordering=keys,
        operator_ordering=keys,
        active=np.ones(len(keys), bool),
        source=source,
        prior_filter=prior_filter,
        responses=r,
    )

    def unpack(values):
        c = np.zeros_like(model.coefficients.cosine)
        s = c.copy()
        for (k, n, m), v in zip(keys, values, strict=True):
            (c if k == "C" else s)[harmonic_index(n, m)] = v
        return Harmonics(c, s)

    return (
        replace(model, coefficients=unpack(y), errors={}),
        {label: unpack(a[:, i]) for i, label in enumerate(modes)},
        identity,
    )
