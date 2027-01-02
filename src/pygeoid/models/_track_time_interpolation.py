"""Interpolate already sampled monthly fields in time, not space."""

from bisect import bisect_left
from collections.abc import Mapping, Set
from math import fsum
from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in
from thegeodesy.referencing import Epoch

from ._gravity import _ids
from ._monthly_series import _month_index


class _TrackTimeInterpolation(NamedTuple):
    ids: tuple[str, ...]
    epochs: tuple[Epoch, ...]
    values: u.Quantity
    mask: np.ndarray
    brackets: tuple
    weights: tuple
    reasons: tuple


def _track_time_interpolation(rows, queries, *, unit):
    """Interpolate existing track samples at explicitly dated positions.

    Parameters
    ----------
    rows : iterable of tuple
        (month, centre epoch, ordered track IDs, samples, missing mask).
        Consecutive (year, month) labels, increasing scalar Epoch centres,
        and samples at the same labelled physical track positions for
        every centre. Explicit gap rows retain their intended centre and
        IDs but have samples and mask None. A True mask denotes missing.
    queries : iterable of tuple
        (track ID, scalar Epoch) for each requested position, in the same
        order as the samples. One query time per track ID.
    unit : Unit
        Common physical unit for the supplied nominal fields and result.

    Returns
    -------
    _TrackTimeInterpolation
        Ordered IDs and epochs, values in unit (NaN where missing), mask,
        bracket month pairs, left and right weights, and missing reasons.
        An exact centre has that month repeated and weights (1, 0).

    Notes
    -----
    Interpolation is linear in elapsed SI nanoseconds between explicitly
    supplied centres, not in a nominal fraction of a month. All epochs
    share the same scale and leap-second table. No extrapolation, gap
    bridging, spatial interpolation, uncertainty propagation or inferred
    centre dates. A missing bracket or masked endpoint remains missing.
    The caller declares that the samples share the physical functional,
    reference and track positions; a matching ID does not prove geometry.

    Examples
    --------
    >>> a, b = Epoch(2451545, scale="tt"), Epoch(2451547, scale="tt")
    >>> target = Epoch(2451546, scale="tt")
    >>> rows = [((2020, 1), a, ("p",), [2]*u.m, [False]),
    ...         ((2020, 2), b, ("p",), [6]*u.m, [False])]
    >>> r = _track_time_interpolation(rows, [("p", target)], unit=u.m)
    >>> r.values.m_as(u.m).tolist()
    [4.0]
    """
    if not isinstance(unit, u.Unit):
        raise TypeError("Expected common field unit")
    if isinstance(rows, (str, bytes, Mapping, Set)) or isinstance(
        queries, (str, bytes, Mapping, Set)
    ):
        raise ValueError("Expected ordered monthly samples and queries")
    queries = tuple(queries)
    ids = _ids(key for key, _ in queries)
    epochs = tuple(epoch for _, epoch in queries)
    scale = origin = None

    def coordinate(epoch):
        nonlocal scale, origin
        if not isinstance(epoch, Epoch) or epoch.shape != ():
            raise ValueError("Expected scalar declared epoch")
        identity = epoch.scale, epoch.leap_seconds_sha256
        if scale is None:
            scale, origin = identity, epoch
        elif identity != scale:
            raise ValueError("Incompatible epoch scales or leap-second tables")
        return int((epoch - origin).nanoseconds)

    centres, months, samples = [], [], []
    previous = None
    for month, centre, labels, values, mask in rows:
        index = _month_index(month)
        t = coordinate(centre)
        if previous is not None and (index != previous + 1 or t <= centres[-1]):
            raise ValueError("Require consecutive months and increasing centres")
        previous = index
        if _ids(labels) != ids:
            raise ValueError("Mismatched ordered track IDs")
        if values is None:
            if mask is not None:
                raise ValueError("Gap cannot carry a sample mask")
            sample = None
        else:
            raw = magnitude_in(values, unit)
            v, m = np.asarray(raw), np.asarray(mask)
            if (
                np.ma.isMaskedArray(raw)
                or np.ma.isMaskedArray(mask)
                or hasattr(mask, "units")
                or v.dtype.kind not in "fiu"
                or m.dtype != bool
                or v.shape != (len(ids),)
                or m.shape != v.shape
                or not np.isfinite(v[~m]).all()
            ):
                raise ValueError("Invalid labelled monthly samples")
            with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                converted = v.astype(float)
            if not np.isfinite(converted[~m]).all() or np.any(
                (v[~m] != 0) & (converted[~m] == 0)
            ):
                raise ValueError("Unrepresentable monthly sample")
            sample = converted, m.copy()
        centres.append(t)
        months.append(month)
        samples.append(sample)
    if not centres:
        raise ValueError("At least one explicit centre required")

    values = np.full(len(ids), np.nan)
    missing = np.ones(len(ids), dtype=bool)
    brackets, weights, reasons = [], [], []
    for i, epoch in enumerate(epochs):
        t = coordinate(epoch)
        j = bisect_left(centres, t)
        if j == len(centres) or (j == 0 and t != centres[0]):
            raise ValueError("Extrapolation outside explicit centres")
        if centres[j] == t:
            left = right = j
            w = (1.0, 0.0)
        else:
            left, right = j - 1, j
            dt = centres[right] - centres[left]
            w = ((centres[right] - t) / dt, (t - centres[left]) / dt)
        brackets.append((months[left], months[right]))
        weights.append(w)
        a, b = samples[left], samples[right]
        if a is None or b is None:
            reasons.append("gap")
        elif a[1][i] or b[1][i]:
            reasons.append("masked endpoint")
        else:
            values[i] = (
                a[0][i] if left == right else fsum((w[0] * a[0][i], w[1] * b[0][i]))
            )
            if not np.isfinite(values[i]):
                raise ValueError("Unrepresentable temporal interpolation")
            missing[i] = False
            reasons.append(None)
    missing.flags.writeable = False
    return _TrackTimeInterpolation(
        ids,
        epochs,
        values * unit,
        missing,
        tuple(brackets),
        tuple(weights),
        tuple(reasons),
    )
