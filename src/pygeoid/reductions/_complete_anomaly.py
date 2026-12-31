"""Combine already supplied degree potentials for complete spherical anomalies."""

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in


def _complete_anomaly(global_potential, topographic_potential, *, degrees, radius):
    """Return global anomaly, inward topographic attraction, and difference.

    The last axis contains common-reference degree potentials at the
    specified evaluation radii, in m²/s². Uz and Ince (2026), doi:10.1093/gji/ggaf473,
    eqs 3–6, give the inward-positive result in m/s². To obtain it,
    apply n-1 to global terms and n+1 to topographic terms, divide by r.
    """
    if hasattr(degrees, "units") or np.ma.is_masked(degrees):
        raise ValueError("Expected unmasked degree indices")
    for value in (global_potential, topographic_potential, radius):
        if isinstance(value, u.Quantity) and (
            np.ma.is_masked(value.magnitude)
            or np.asarray(value.magnitude).dtype.kind not in "fiu"
        ):
            raise ValueError("Expected unmasked real potentials and radii")
    n = np.asarray(degrees)
    a = np.asarray(magnitude_in(global_potential, u.m**2 / u.s**2))
    b = np.asarray(magnitude_in(topographic_potential, u.m**2 / u.s**2))
    r = np.asarray(magnitude_in(radius, u.m))
    if (
        n.ndim != 1
        or not n.size
        or n.dtype.kind not in "iu"
        or np.any(n < 0)
        or len(set(n)) != len(n)
        or a.shape != b.shape
        or a.shape[-1:] != n.shape
        or r.shape != a.shape[:-1]
    ):
        raise ValueError("Incompatible degree and radius support")
    if not all(np.isfinite(v).all() for v in (a, b, r)) or np.any(r <= 0):
        raise ValueError("Expected finite terms and positive radii")
    with np.errstate(over="raise", invalid="raise"):
        g = np.sum(a * (n.astype(float) - 1), axis=-1) / r
        t = np.sum(b * (n.astype(float) + 1), axis=-1) / r
        unit = u.m / u.s**2
        return g * unit, t * unit, (g - t) * unit
