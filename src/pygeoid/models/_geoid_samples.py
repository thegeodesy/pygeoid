"""Match independent labelled geoid-height input samples."""

import numpy as np

from ._geoid_height import _geoid_height
from ._gravity import _ids


def _geoid_samples(ids, columns, *, density, G):
    """Columns are (ordered IDs, values, missing mask) for T0, Ts, gamma, H."""
    ids = _ids(ids)
    if len(columns) != 4:
        raise ValueError("Invalid sample identities")
    data = []
    mask = np.zeros(len(ids), bool)
    for labels, value, missing in columns:
        if (
            _ids(labels) != ids
            or value.shape != (len(ids),)
            or np.ma.is_masked(missing)
            or np.asarray(missing).dtype != bool
            or np.shape(missing) != (len(ids),)
        ):
            raise ValueError("Mismatched sample support")
        mask |= missing
        data.append(value)
    valid = ~mask
    if density.shape:
        if density.shape != mask.shape:
            raise ValueError("Mismatched density support")
        density = density[valid]
    if G.shape:
        raise ValueError("Expected a scalar gravitational constant")
    values = _geoid_height(*(q[valid] for q in data), density, G)
    result = []
    for q in values:
        full = np.full(len(ids), np.nan)
        full[valid] = q.magnitude
        result.append(full * q.units)
    return ids, mask, tuple(result)
