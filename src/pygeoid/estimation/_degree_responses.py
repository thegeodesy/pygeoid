"""Label shared source modes and preserve cross-degree covariance."""

import numpy as np

from ._spectrum_responses import _paired_responses, _source_factor


def _degree_responses(
    left, right, left_modes, right_modes, covariance, *, mode_ids, complete
):
    """Mode amplitudes are dimensionless canonical coefficient changes."""
    ids = tuple(mode_ids)
    a, b = tuple(left_modes), tuple(right_modes)
    if (
        len(ids) != len(a)
        or len(set(ids)) != len(ids)
        or any(not isinstance(x, str) or not x.strip() for x in ids)
    ):
        raise ValueError("Invalid source mode identities")
    result = _paired_responses(left, right, a, b, covariance, complete=complete)
    std, factor = _source_factor(np.asarray(covariance, dtype=float))
    for key in ("power", "amplitude"):
        r = result[key + "_response"]
        projected = (r * std) @ factor
        result[key + "_covariance"] = projected @ projected.T
    return ids, result
