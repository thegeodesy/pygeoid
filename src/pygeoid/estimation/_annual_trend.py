"""Weighted annual and trend fit on irregular explicit elapsed times."""

import numpy as np
from thegeodesy import u
from thegeodesy.analysis import adjust_linear
from thegeodesy.metrology import magnitude_in


class _InsufficientSupport(ValueError):
    """Too few valid rows for a four-parameter fit."""


def _annual_trend(times, observations, *, origin, weights, valid):
    """Fit constant, rate per 365.25 days, sine and cosine in supplied units.

    Origin is a scalar elapsed time on the same scale as times. Weights
    are inverse variances in squared observation magnitude units.
    Return adjustment, units, retained mask and phase in radians for
    amplitude * sin(2πt + phase). Omit phase for an amplitude below
    one largest directional standard uncertainty or numerical resolution.
    """
    t = magnitude_in(times, u.day)
    o = magnitude_in(origin, u.day)
    if not isinstance(observations, u.Quantity):
        raise TypeError("Explicit observation units required")
    numeric = (t, o, observations.magnitude, weights)
    if (
        hasattr(weights, "units")
        or np.ma.is_masked(valid)
        or any(
            np.ma.is_masked(v) or np.asarray(v).dtype.kind not in "fiu" for v in numeric
        )
    ):
        raise ValueError("Expected real magnitudes and explicit support")
    t, o, y, w = (np.asarray(v, dtype=float) for v in numeric)
    mask = np.asarray(valid)
    if (
        t.ndim != 1
        or o.ndim
        or any(x.shape != t.shape for x in (y, w, mask))
        or mask.dtype != bool
        or not np.isfinite(o)
        or not np.isfinite(t).all()
        or not np.isfinite(y[mask]).all()
        or not np.isfinite(w[mask]).all()
        or np.any(w[mask] <= 0)
    ):
        raise ValueError("Invalid observation support")
    if mask.sum() < 4:
        raise _InsufficientSupport("Invalid observation support")
    days = t[mask] - o
    angle = 2 * np.pi * (np.remainder(days, 365.25) / 365.25)
    design = np.column_stack(
        (np.ones_like(days), days / 365.25, np.sin(angle), np.cos(angle))
    )
    # Half-year sampling may leave only round-off in the sine column.
    # Check geometric rank against unit-amplitude periodic responses.
    scales = [1.0, max(1.0, np.max(np.abs(days)) / 365.25), 1.0, 1.0]
    fit = adjust_linear(design, y[mask], 1 / w[mask], column_scales=scales)
    val = fit.parameters
    amp = np.hypot(val[2], val[3])
    # Conservative resolution threshold based on the joint harmonic covariance.
    limit = np.sqrt(np.max(np.linalg.eigvalsh(fit.covariance[2:, 2:])))
    # Round-off in the constant and trend can swamp tiny harmonics.
    # Propagate one input ulp through the gain, with a margin for the fit.
    resolution = (
        8 * np.finfo(float).eps * np.linalg.norm(np.abs(fit.gain[2:]) @ np.abs(y[mask]))
    )
    phase = (
        None if amp <= max(limit, resolution) else np.arctan2(val[3], val[2]) * u.rad
    )
    return fit, observations.units, mask.copy(), phase


def _dated_trend(months, epochs, observations, *, reference, weights, valid, windows):
    """Fit on explicit naive civil timestamps and retain original labels/windows."""
    from datetime import datetime

    from pygeoid.models._low_degree import _valid_month

    months, epochs, windows = tuple(months), tuple(epochs), tuple(windows)
    if (
        len(months) != len(epochs)
        or len(windows) != len(epochs)
        or not all(_valid_month(month) for month in months)
        or len(set(months)) != len(months)
    ):
        raise ValueError("Invalid or duplicate month labels")
    if (
        not isinstance(reference, datetime)
        or reference.tzinfo is not None
        or reference.fold
    ):
        raise ValueError("Explicit naive civil reference required")
    days = []
    for t, (start, end) in zip(epochs, windows, strict=True):
        if any(
            not isinstance(v, datetime) or v.tzinfo is not None or v.fold
            for v in (t, start, end)
        ):
            raise ValueError("Explicit naive timestamps required")
        if not start <= t < end:
            raise ValueError("Epoch outside supplied coverage")
        days.append((t - reference).total_seconds() / 86400)
    result = _annual_trend(
        np.array(days) * u.day,
        observations,
        origin=0 * u.day,
        weights=weights,
        valid=valid,
    )
    return months, epochs, windows, reference, result
