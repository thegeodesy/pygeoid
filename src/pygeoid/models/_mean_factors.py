"""Analytic single-segment mean factors in caller-supplied numerical years."""

import numpy as np

from ._temporal_factors import _temporal_factor, _years


def _mean_factor(kind, start, end, *, period=None):
    """Average signed factors over a strictly positive numerical time span."""
    a, b = np.broadcast_arrays(_years(start), _years(end))
    if not np.isfinite(a).all() or not np.isfinite(b).all() or np.any(b <= a):
        raise ValueError("Invalid time span")
    with np.errstate(over="ignore"):
        width = b - a
        total = a + b
    midpoint = np.where(np.isfinite(total), total * 0.5, a * 0.5 + b * 0.5)
    if not np.isfinite(width).all():
        raise ValueError("Unrepresentable span")
    if kind in ("constant", "linear"):
        return _temporal_factor(kind, midpoint, period=period)
    p = _years(period)
    if np.any(p <= 0) or not np.isfinite(p).all():
        raise ValueError("Invalid period")
    with np.errstate(over="ignore", divide="ignore"):
        cycles = width / p
    if not np.isfinite(cycles).all() or np.any(cycles > 2**52):
        raise ValueError("Unrepresentable periodic phase")
    # Work in cycles so halving a subnormal duration cannot erase the shift.
    phase = np.fmod(a, p) / p + 0.5 * np.fmod(cycles, 2.0)
    sinc = np.where((cycles != 0) & (cycles == np.rint(cycles)), 0, np.sinc(cycles))
    return _temporal_factor(kind, phase, period=1.0) * sinc
