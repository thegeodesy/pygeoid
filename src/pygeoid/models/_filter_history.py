"""Validate declared monthly filter history and exact operator identity."""

from collections.abc import Mapping, Set

import numpy as np

from ._filter_operator import _harmonic_operator


def _filter_history(
    model,
    matrix,
    *,
    centre,
    release,
    degree,
    product,
    identity,
    expected_identity,
    ordering,
    operator_ordering,
    modes,
    complete,
    prior,
):
    """Do not infer a DDK solution from supplied matrix values."""
    if any(
        isinstance(v, (Mapping, Set, str, bytes)) or np.ma.is_masked(v)
        for v in (ordering, operator_ordering)
    ):
        raise ValueError("Expected ordered coefficient identities")
    ordering = tuple(ordering)
    if (
        type(degree) is not int
        or centre not in ("CSR", "GFZ", "JPL")
        or release != "RL06"
        or degree not in (60, 96)
        or product not in ("raw", *(f"DDK{i}" for i in range(1, 9)))
        or not identity
        or identity != expected_identity
        or ordering != tuple(operator_ordering)
    ):
        raise ValueError("Invalid product or operator identity")
    if product != "raw" or prior:
        raise ValueError("Already filtered")
    if model.degree > degree:
        raise ValueError("Model exceeds declared product bandwidth")
    return _harmonic_operator(
        model,
        matrix,
        ordering=ordering,
        source=identity,
        prior_filter=None,
        modes=modes,
        complete=complete,
    )
