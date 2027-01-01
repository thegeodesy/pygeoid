"""Exact gravity magnitude comparisons at explicitly matched P and Q."""

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in


def _point_anomaly(actual, normal_p, normal_q, *, ids):
    """Each input is (ordered evaluation IDs, acceleration vectors)."""
    ids = tuple(ids)
    arrays = []
    for labels, quantity in (actual, normal_p, normal_q):
        v = magnitude_in(quantity, u.m / u.s**2)
        if (
            tuple(labels) != ids
            or np.ma.is_masked(v)
            or np.asarray(v).dtype.kind not in "fiu"
            or np.shape(v) != (len(ids), 3)
            or not np.isfinite(v).all()
        ):
            raise ValueError("Invalid matched vector support")
        arrays.append(np.asarray(v, dtype=float))
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Duplicate site identity")
    a, p, q = arrays
    norms = [np.hypot(np.hypot(v[:, 0], v[:, 1]), v[:, 2]) for v in arrays]
    g, gp, gq = norms
    if np.any(gp <= 0) or np.any(gq <= 0):
        raise ValueError("Undefined normal direction")
    unit = u.m / u.s**2
    return (
        ids,
        (g - gp) * unit,
        (g - gq) * unit,
        np.sum((a - p) * (p / gp[:, None]), axis=1) * unit,
        np.sum((a - q) * (q / gq[:, None]), axis=1) * unit,
    )
