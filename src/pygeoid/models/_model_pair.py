"""Explicit alignment of two complete static fields."""

import numpy as np

from ._model import GravityModel


def _align_pair(left, right, *, min_degree, max_degree, gm, radius, complete):
    """Select and rescale both operands without inferring any convention.

    complete is a caller assertion for each operand; source omission notes
    are also refused. No scientific validation of missing external evidence.
    """
    support = tuple(complete)
    if (
        not isinstance(left, GravityModel)
        or not isinstance(right, GravityModel)
        or len(support) != 2
        or any(flag is not True for flag in support)
    ):
        raise ValueError("Explicit complete model support required")
    if any(
        getattr(left, k) is None or getattr(left, k) != getattr(right, k)
        for k in ("body", "frame", "tide_system")
    ):
        raise ValueError("Incompatible or unknown model convention")
    for model in (left, right):
        if model.source is not None and any(
            "omitted" in note.lower() for note in model.source.notes
        ):
            raise ValueError("Ambiguous omitted support")
    if any(
        isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer))
        for v in (min_degree, max_degree)
    ):
        raise ValueError("Explicit integer band required")
    return tuple(
        m.select(min_degree=int(min_degree), max_degree=int(max_degree)).with_reference(
            gm=gm, radius=radius
        )
        for m in (left, right)
    )
