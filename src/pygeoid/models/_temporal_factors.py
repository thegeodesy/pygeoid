"""Signed temporal coefficient factors for already selected segments."""

from datetime import datetime
from fractions import Fraction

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


def _temporal_sum(base, terms, *, year):
    """Accumulate real C/S pairs and return signed factors in input order.

    Each term is (kind, C/S amplitude pair, origin, period).
    """
    from math import fsum

    t = _years(year)
    b = _years(base)
    if t.ndim or not np.isfinite(t) or b.shape != (2,) or not np.isfinite(b).all():
        raise ValueError("Invalid base or numerical year")
    values = [b]
    factors = []
    for kind, amplitude, origin, period in terms:
        a, origin = _years(amplitude), _years(origin)
        if a.shape != (2,) or origin.ndim or not np.isfinite(a).all():
            raise ValueError("Invalid temporal term")
        with np.errstate(over="ignore", invalid="ignore"):
            f = _temporal_factor(kind, t - origin, period=period)
            if f.ndim:
                raise ValueError("Expected scalar factor")
            response = a * f
        if not np.isfinite(response).all():
            raise ValueError("Invalid temporal response")
        values.append(response)
        factors.append(float(f))
    result = np.array([fsum(v[i] for v in values) for i in range(2)])
    return result, np.array(factors)


def _civil_instants(*values):
    if any(type(v) is not datetime or v.tzinfo is not None or v.fold for v in values):
        raise ValueError("Expected unambiguous naive Gregorian datetimes")


def _civil_elapsed(epoch, origin, *, convention):
    """Exact elapsed years on an explicitly chosen civil calendar.

    The gregorian-julian-year convention counts proleptic Gregorian civil
    days of 86400 seconds and divides by 365.25 days. It does not identify
    the timestamps with UTC, TT or any other physical time scale.
    """
    _civil_instants(epoch, origin)
    if convention != "gregorian-julian-year":
        raise ValueError("Unsupported civil year convention")
    delta = epoch - origin
    micros = (delta.days * 86400 + delta.seconds) * 1000000 + delta.microseconds
    return Fraction(micros, 31557600000000)


def _civil_temporal_factor(kind, epoch, origin, *, start, end, convention, period=None):
    """Select a half-open civil validity interval before evaluating a factor.

    The term origin may precede or follow the epoch. Only the exact
    difference, not a rounded decimal representation of either timestamp,
    is converted to float years for the numerical factor.
    """
    _civil_instants(epoch, origin, start, end)
    if not start <= epoch < end:
        raise ValueError("Epoch outside civil validity window")
    elapsed = _civil_elapsed(epoch, origin, convention=convention)
    return _temporal_factor(kind, float(elapsed), period=period)
