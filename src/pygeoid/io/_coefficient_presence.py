"""Validate static packed support independently of coefficient values."""

from numbers import Integral

import numpy as np
from thegeodesy.numerics import harmonic_index, harmonic_size


def _validate_presence(presence, degree, *, zero_degrees):
    """Return sorted explicitly omitted degrees, without modifying presence."""
    if (
        isinstance(degree, (bool, np.bool_))
        or not isinstance(degree, Integral)
        or degree < 0
    ):
        raise ValueError("Expected nonnegative integer maximum degree")
    # Convert before adding one to avoid fixed-width integer overflow.
    degree = int(degree)
    if np.ma.is_masked(presence):
        raise ValueError("Presence mask contains unavailable entries")
    mask = np.asarray(presence)
    if mask.dtype != np.bool_ or mask.shape != (harmonic_size(degree),):
        raise ValueError("Expected packed boolean presence mask of correct length")
    omitted = tuple(zero_degrees)
    if any(
        isinstance(n, (bool, np.bool_))
        or not isinstance(n, Integral)
        or not 1 <= n <= degree
        for n in omitted
    ) or len(set(omitted)) != len(omitted):
        raise ValueError("Expected distinct omitted positive degrees")
    omitted = set(omitted)
    if not mask[0]:
        raise ValueError("Missing C00")
    for n in range(1, degree + 1):
        row = mask[harmonic_index(n, 0) : harmonic_size(n)]
        if n in omitted:
            if row.any():
                raise ValueError(f"Conflicting omission at degree {n}")
        elif not row.all():
            raise ValueError(f"Incomplete degree {n}")
    return tuple(sorted(map(int, omitted)))
