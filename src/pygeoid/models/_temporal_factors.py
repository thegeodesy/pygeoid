"""Signed temporal coefficient factors for already selected segments."""

import numpy as np


def _years(value):
    """Reject unit stripping and implicit filling of masked epochs."""
    if hasattr(value, "units") or np.ma.is_masked(value):
        raise ValueError("Expected unmasked numerical years")
    x = np.asarray(value)
    if x.dtype.kind not in "fiu":
        raise ValueError("Expected real numerical years")
    return x.astype(float, copy=False)


def _temporal_factor(kind, elapsed, *, period=None):
    """Return the factor and hence the signed response to a term's amplitude.

    Elapsed times and periodic lengths are numerical years on the caller's
    declared scale; no interval selection or calendar conversion occurs.
    """
    t = _years(elapsed)
    if not np.isfinite(t).all():
        raise ValueError("Nonfinite elapsed years")
    if kind in ("constant", "linear"):
        if period is not None:
            raise ValueError("Unexpected period")
        return np.ones_like(t) if kind == "constant" else t.copy()
    if kind not in ("sine", "cosine") or period is None:
        raise ValueError("Expected periodic kind and period")
    p = _years(period)
    if not np.isfinite(p).all() or np.any(p <= 0):
        raise ValueError("Expected positive finite period")
    phase = 2 * np.pi * (np.fmod(t, p) / p)
    return np.sin(phase) if kind == "sine" else np.cos(phase)
