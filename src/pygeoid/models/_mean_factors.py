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


def _mean_segments(segments, *, start, end):
    """Return mean over covered duration, coverage and signed term weights.

    Entries are (segment start, end, kind, amplitude, origin, period).
    Distinct terms may share a segment. Count its duration once and
    exclude gaps from the average.
    """
    from math import fsum

    def scalar(value):
        x = _years(value)
        if x.ndim or not np.isfinite(x):
            raise ValueError("Expected a finite scalar")
        return float(x)

    a, b = scalar(start), scalar(end)
    if not a < b or not np.isfinite(b - a):
        raise ValueError("Invalid interval")
    widths = {}
    terms = set()
    amplitudes = []
    responses = []
    for lo, hi, kind, amplitude, origin, period in segments:
        lo, hi, origin = map(scalar, (lo, hi, origin))
        if period is not None:
            period = scalar(period)
        identity = lo, hi, kind, period
        if lo >= hi or identity in terms:
            raise ValueError("Duplicate term or invalid segment")
        terms.add(identity)
        left, right = max(a, lo), min(b, hi)
        width = max(0.0, right - left)
        widths[lo, hi] = width
        if width:
            factor = float(
                _mean_factor(kind, left - origin, right - origin, period=period)
            )
        else:
            _temporal_factor(kind, 0.0, period=period)
            factor = 0.0
        amplitudes.append(scalar(amplitude))
        responses.append((width, factor))

    windows = sorted(widths)
    if any(x[1] > y[0] for x, y in zip(windows, windows[1:])):
        raise ValueError("Overlapping segments")
    coverage = fsum(widths.values())
    if not coverage:
        return None, 0.0, np.zeros(len(responses))
    weights = np.array([(width / coverage) * factor for width, factor in responses])
    return fsum(amplitudes * weights), coverage / (b - a), weights
