"""Additional signed density responses for a previously corrected slab."""

from collections.abc import Mapping

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in


def _real(value, unit):
    raw = magnitude_in(value, unit)
    if np.ma.is_masked(raw) or np.asarray(raw).dtype.kind not in "fiu":
        raise ValueError("Expected real magnitudes with an explicit support mask")
    return np.asarray(raw, dtype=float)


def _slab_responses(
    height, *, gravitational_constant, density_responses, existing, missing, restore
):
    """Return source-keyed signed acceleration responses including height inputs.

    Supply scalar or aligned density perturbations for the selected density
    contrast, with shared source labels. Existing signed acceleration
    responses already include height response and are not recomputed.
    """
    h = _real(height, u.m)
    g = _real(gravitational_constant, u.m**3 / u.kg / u.s**2)
    mask = np.asarray(missing)
    if (
        not isinstance(density_responses, Mapping)
        or not isinstance(existing, Mapping)
        or np.ma.is_masked(missing)
        or h.ndim != 1
        or mask.dtype != bool
        or mask.shape != h.shape
        or g.ndim
        or not np.isfinite(g)
        or g <= 0
        or type(restore) is not bool
        or not np.isfinite(h[~mask]).all()
    ):
        raise ValueError("Invalid slab response support")
    # Combine binary exponents separately to avoid losing an intermediate
    # product when the signed acceleration itself is representable.
    gm, ge = np.frexp(g)
    hm, he = np.frexp(h[~mask])
    out = {}
    unit = u.m / u.s**2
    for key in set(existing) | set(density_responses):
        if (
            key is None
            or (isinstance(key, str) and not key.strip())
            or (isinstance(key, (float, np.floating)) and not np.isfinite(key))
        ):
            raise ValueError("Missing source identity")
        a = _real(existing[key], unit) if key in existing else np.zeros_like(h)
        d = (
            _real(density_responses[key], u.kg / u.m**3)
            if key in density_responses
            else np.zeros_like(h)
        )
        if (
            a.shape != h.shape
            or d.shape not in ((), h.shape)
            or not np.isfinite(a[~mask]).all()
            or not np.isfinite(np.broadcast_to(d, h.shape)[~mask]).all()
        ):
            raise ValueError("Invalid source response shape")
        dm, de = np.frexp(np.broadcast_to(d, h.shape)[~mask])
        response = np.zeros_like(h)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            change = np.ldexp(
                (1 if restore else -1) * 2 * np.pi * gm * hm * dm, ge + he + de
            )
            response[~mask] = a[~mask] + change
        if not np.isfinite(response).all() or np.any(
            (change == 0) & (dm != 0) & (hm != 0)
        ):
            raise ValueError("Unrepresentable slab response")
        out[key] = response * unit
    return out
