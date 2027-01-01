"""Matched, explicitly identified spherical degree potential layers."""

import numpy as np
from thegeodesy.metrology import magnitude_in, u

from ._complete_anomaly import _isostatic_response


def _layer_anomaly(global_field, layers, *, degrees, radius, body):
    """Each field is (identity, body, evaluation radius, degrees, potential)."""
    identity, gb, gr, gn, g = global_field
    ref = magnitude_in(gr, u.m)
    if (
        identity is None
        or (isinstance(identity, str) and not identity.strip())
        or gb != body
        or np.ma.is_masked(ref)
        or not np.array_equal(ref, magnitude_in(radius, u.m))
        or np.ma.is_masked(gn)
        or not np.array_equal(gn, degrees)
    ):
        raise ValueError("Inconsistent global field reference")
    checked = []
    for k, b, r, n, v in layers:
        if k == identity or np.ma.is_masked(n) or not np.array_equal(n, degrees):
            raise ValueError("Duplicate field or incompatible degree labels")
        checked.append((k, b, r, v))
    return _isostatic_response(g, checked, degrees=degrees, radius=radius, body=body)
