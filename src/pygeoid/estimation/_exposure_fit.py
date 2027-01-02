"""Annual adjustment of uniformly averaged values on explicit observing arcs."""

from datetime import datetime
from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.analysis import LinearAdjustment, adjust_linear
from thegeodesy.metrology import magnitude_in

from pygeoid.models._low_degree import _valid_month

# A Julian year in integer microseconds. Calendar labels are not durations.
_YEAR = 36525 * 864 * 1_000_000


class _ExposureDesign(NamedTuple):
    months: tuple
    windows: tuple
    reference: datetime
    time_scale: str
    matrix: np.ndarray


class _ExposureFit(NamedTuple):
    design: _ExposureDesign
    adjustment: LinearAdjustment
    parameter_units: tuple


def _civil(value):
    if not isinstance(value, datetime) or value.tzinfo is not None or value.fold:
        raise ValueError("Require explicit naive civil timestamps")
    return value


def _microseconds(delta):
    return (delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds


def _averaged_design(months, windows, *, reference, time_scale):
    """Return rows averaging (1, elapsed Julian years, annual sine, cosine).

    Months are unique (year, month) labels, not inferred observing epochs.
    Supply one nonempty sequence of disjoint half-open (start, end)
    datetime intervals per label; order within and between rows is retained.
    Uniform exposure per elapsed time is assumed only inside each interval.
    Missing arcs contribute no exposure. Overlap across different labels is
    permitted; any associated dependence belongs in the observation covariance.

    The supported time scale, "civil_86400s", treats naive Gregorian days as
    exactly 86400 seconds, including February 29 but not leap seconds.
    Reference sets both trend zero and sine phase zero; the annual period is
    exactly 365.25 such days, not a calendar year. No conversion from UTC,
    TT or other time scales is implied.

    >>> ref = datetime(2020, 1, 1)
    >>> end = datetime(2020, 12, 31, 6)
    >>> d = _averaged_design([(2020, 1)], [[(ref, end)]],
    ...                      reference=ref, time_scale="civil_86400s")
    >>> d.matrix.round(14).tolist()
    [[1.0, 0.5, 0.0, 0.0]]
    """
    _civil(reference)
    if time_scale != "civil_86400s":
        raise ValueError("Unsupported time scale")
    months, windows = tuple(months), tuple(windows)
    if (
        not months
        or len(months) != len(windows)
        or not all(_valid_month(month) for month in months)
        or len(set(months)) != len(months)
    ):
        raise ValueError("Require unique explicit month labels and matching windows")
    rows, support = [], []
    for arcs in windows:
        arcs = tuple(tuple(arc) for arc in arcs)
        if not arcs or any(len(arc) != 2 for arc in arcs):
            raise ValueError("Require nonempty pairs of interval endpoints")
        spans = []
        for start, end in arcs:
            start, end = _civil(start), _civil(end)
            if start >= end:
                raise ValueError("Require strictly positive interval duration")
            spans.append((start, end))
        ordered = sorted(spans)
        if any(b[0] < a[1] for a, b in zip(ordered, ordered[1:])):
            raise ValueError("Overlapping arcs in one observing window")
        weights, means = [], []
        for start, end in spans:
            a = _microseconds(start - reference)
            duration = _microseconds(end - start)
            mid = 2 * a + duration
            angle = np.pi * (((mid + _YEAR) % (2 * _YEAR) - _YEAR) / _YEAR)
            # Integral mean = harmonic at midpoint times sinc(duration/P).
            # Reduce the numerator exactly before evaluating sine, so a
            # full period contributes zero and short arcs remain stable.
            cycles, remainder = divmod(duration + _YEAR // 2, _YEAR)
            remainder -= _YEAR // 2
            attenuation = (
                (-1) ** (cycles % 2)
                * np.sin(np.pi * remainder / _YEAR)
                / (np.pi * duration / _YEAR)
            )
            means.append(
                (
                    mid / (2 * _YEAR),
                    attenuation * np.sin(angle),
                    attenuation * np.cos(angle),
                )
            )
            weights.append(duration)
        mean = np.average(means, axis=0, weights=np.asarray(weights, dtype=float))
        rows.append((1.0, *mean))
        support.append(arcs)
    return _ExposureDesign(
        months, tuple(support), reference, time_scale, np.array(rows)
    )


def _exposure_fit(months, windows, observations, *, reference, time_scale, covariance):
    """Adjust labelled averages with supplied absolute observation covariance.

    Observations are one finite quantity per label in caller order;
    covariance is a square quantity in compatible squared observation units
    in that same order (positive definite, no inferred or rescaled errors).
    The adjustment uses magnitudes of the supplied observation unit for
    constant, sine and cosine, and that unit per Julian year for the trend.
    Covariance and gain use these numerical parameter coordinates; explicit
    parameter units accompany the result. Signs and physical interpretation
    are those of the input observable, with no spatial, height, body, tide
    or coefficient convention conversion. Omit missing observations and
    their covariance rows/columns explicitly; a supplied zero is a datum.
    """
    design = _averaged_design(
        months, windows, reference=reference, time_scale=time_scale
    )
    if not isinstance(observations, u.Quantity) or not isinstance(
        covariance, u.Quantity
    ):
        raise TypeError("Require explicit observation and covariance units")
    unit = observations.units
    y, c = observations.magnitude, magnitude_in(covariance, unit**2)
    n = len(design.months)
    for values, shape in ((y, (n,)), (c, (n, n))):
        arr = np.asarray(values)
        if (
            np.ma.is_masked(values)
            or arr.dtype.kind not in "fiu"
            or arr.shape != shape
            or not np.isfinite(arr).all()
        ):
            raise ValueError("Invalid labelled observations or covariance")
    matrix = design.matrix
    adjustment = adjust_linear(
        matrix,
        y,
        c,
        column_scales=[1.0, max(1.0, np.max(np.abs(matrix[:, 1]))), 1.0, 1.0],
    )
    return _ExposureFit(design, adjustment, (unit, unit / u.year, unit, unit))
