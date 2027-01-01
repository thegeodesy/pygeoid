"""Radial derivatives of supplied degree potentials."""

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in


def _radial_terms(degree, potential, radius):
    """Return outward first and second derivatives by degree, excluding spin."""
    n = np.asarray(degree)
    v = magnitude_in(potential, u.m**2 / u.s**2)
    r = magnitude_in(radius, u.m)
    if (
        np.ma.is_masked(degree)
        or not n.size
        or n.ndim != 1
        or n.dtype.kind not in "iu"
        or np.any(n < 0)
        or np.any(n[1:] <= n[:-1])
        or any(
            np.ma.is_masked(x)
            or np.asarray(x).dtype.kind not in "fiu"
            or not np.isfinite(x).all()
            for x in (v, r)
        )
        or np.shape(v)[-1:] != n.shape
        or (np.ndim(r) and np.shape(r) != np.shape(v)[:-1])
        or np.any(np.asarray(r) <= 0)
    ):
        raise ValueError("Invalid degree potentials or radii")
    r = np.asarray(r)[..., None]
    with np.errstate(over="raise", invalid="raise"):
        d = -(n.astype(float) + 1) * (v / r)
        dd = -(n.astype(float) + 2) * (d / r)
    return d * u.m / u.s**2, dd / u.s**2
