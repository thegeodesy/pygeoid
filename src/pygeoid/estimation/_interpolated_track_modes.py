"""Apply declared two-epoch weights to existing signed track responses."""

from dataclasses import dataclass
from math import fsum

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in
from thegeodesy.referencing import Epoch

from pygeoid.models._gravity import _ids
from pygeoid.models._low_degree import _valid_month

from ._spectrum_responses import _source_factor
from ._track_responses import _angles, _mask, _TrackMonth


@dataclass(frozen=True, slots=True, eq=False)
class _InterpolatedTrackModes:
    """Retain two dated tracks, supplied interpolation weights and covariance.

    Attributes
    ----------
    samples : tuple of _TrackMonth
        Original left and right endpoint samples, including their distinct
        track coordinates. No intermediate coordinates are inferred.
    epochs : tuple of Epoch
        Left, right and requested target observing epochs, in that order.
    weights : tuple of float
        Supplied left and right dimensionless interpolation weights.
    ids, sources : tuple of str
        Original site and signed source column labels.
    values, responses : pint.Quantity
        Weighted nominal length values and site-by-source signed length
        responses in the requested unit. Missing entries are NaN.
    missing, response_missing : numpy.ndarray
        Nominal sample and individual mode masks. Zero-weight endpoints
        do not enter them.
    covariance : pint.Quantity
        Site-by-site covariance in squared output units from the supplied
        source covariance. Rows with unavailable modes are NaN.
    """

    samples: tuple[_TrackMonth, _TrackMonth]
    epochs: tuple[Epoch, Epoch, Epoch]
    weights: tuple[float, float]
    ids: tuple[str, ...]
    sources: tuple[str, ...]
    values: u.Quantity
    missing: np.ndarray
    responses: u.Quantity
    response_missing: np.ndarray
    covariance: u.Quantity


def _interpolated_track_modes(
    left, right, *, left_epoch, right_epoch, epoch, weights, unit, source_covariance
):
    """Interpolate already sampled monthly track values and signed responses.

    Parameters
    ----------
    left, right : _TrackMonth
        Existing monthly track response rows with distinct month identities
        and identical ordered site and source labels. Gaps remain explicit.
        Coordinates can differ across the two endpoint tracks.
    left_epoch, right_epoch, epoch : Epoch
        Scalar actual endpoint epochs, strictly increasing, and requested
        epoch within the closed endpoint interval. Require the same scale
        and leap-second table; no nominal-month or midpoint conversion.
    weights : array_like
        Explicit pair of nonnegative dimensionless weights summing to one.
        Require consistency with the declared elapsed-time fractions, to
        four binary64 epsilons relative to each nonzero weight. Exact
        endpoint weights must be (1,0) or (0,1); an interior weight cannot
        be zero. Use the supplied weights, not recomputed fractions.
    unit : pint.Unit
        Output length unit for values and response columns.
    source_covariance : array_like
        Explicit finite dimensionless covariance in the ordered source
        amplitude basis. Shared labels identify common signed responses;
        correlations may be negative. No independence is inferred.

    Returns
    -------
    _InterpolatedTrackModes
        Original endpoints, declared epochs and weights, aligned values,
        responses, masks and covariance in source-support order.

    Notes
    -----
    For each fixed pair of endpoint samples apply
    w_left * response_left + w_right * response_right in the common
    source basis before covariance propagation. A missing sample or mode
    at positive weight makes the corresponding output unavailable, not
    zero. No value, coordinate, source mode or epoch is extrapolated.
    This interpolates the supplied track values rather than synthesising
    a field at a new moving location. Physical frame, height functional,
    and compatibility of source amplitudes remain caller declarations.

    Examples
    --------
    >>> from thegeodesy.referencing import Interval
    >>> t = Epoch(2451545, scale="tt")
    >>> a = _TrackMonth("A", ("P",), ("s",), [0]*u.deg, [0]*u.deg,
    ...     [2]*u.m, np.array([False]), [[1]]*u.m, np.array([[False]]))
    >>> b = a._replace(month="B", values=[4]*u.m, responses=[[-1]]*u.m)
    >>> result = _interpolated_track_modes(
    ...     a,b,left_epoch=t,right_epoch=t+Interval(2),epoch=t+Interval(1),
    ...     weights=(.5,.5),unit=u.m,source_covariance=[[1]])
    >>> result.values.magnitude.tolist(), result.covariance.magnitude.tolist()
    ([3.0], [[0.0]])
    """
    if not isinstance(left, _TrackMonth) or not isinstance(right, _TrackMonth):
        raise TypeError("Expected two existing labelled track months")
    ids, sources = _ids(left.ids), _ids(left.sources)
    if (
        any(
            not (
                _valid_month(t.month)
                or isinstance(t.month, str)
                and t.month
                and t.month == t.month.strip()
            )
            for t in (left, right)
        )
        or left.month == right.month
        or _ids(right.ids) != ids
        or _ids(right.sources) != sources
    ):
        raise ValueError("Expected distinct months and common ordered track support")
    epochs = (left_epoch, right_epoch, epoch)
    if any(not isinstance(t, Epoch) or t.shape != () for t in epochs) or any(
        (t.scale, t.leap_seconds_sha256)
        != (left_epoch.scale, left_epoch.leap_seconds_sha256)
        for t in epochs
    ):
        raise ValueError("Require compatible scalar observing epochs")
    duration = int((right_epoch - left_epoch).nanoseconds)
    elapsed = int((epoch - left_epoch).nanoseconds)
    if duration <= 0 or not 0 <= elapsed <= duration:
        raise ValueError("Invalid endpoint or target epoch order")
    w = np.asarray(weights)
    expected = np.array([(duration - elapsed) / duration, elapsed / duration])
    if (
        hasattr(weights, "units")
        or np.ma.isMaskedArray(weights)
        or w.dtype.kind not in "fiu"
        or w.shape != (2,)
        or not np.isfinite(w).all()
        or np.any(w < 0)
        or abs(fsum(w) - 1) > 4 * np.finfo(float).eps
        or np.any((w == 0) != (expected == 0))
        or np.any(abs(w - expected) > 4 * np.finfo(float).eps * expected)
        or (elapsed in (0, duration) and not np.array_equal(w, expected))
    ):
        raise ValueError("Supplied interpolation weights contradict epochs")
    if not isinstance(unit, u.Unit):
        raise TypeError("Expected explicit output length unit")
    magnitude_in(1 * unit, u.m)
    cov = np.asarray(source_covariance)
    if (
        hasattr(source_covariance, "units")
        or np.ma.isMaskedArray(source_covariance)
        or cov.dtype.kind not in "fiu"
        or cov.shape != (len(sources),) * 2
        or not np.isfinite(cov).all()
    ):
        raise ValueError("Expected explicit finite source covariance")
    scale, factor = _source_factor(cov.astype(float))
    shape = (len(ids),)
    response_shape = (*shape, len(sources))

    def field(value, flags, shape):
        mask = _mask(flags, shape)
        raw = magnitude_in(value, unit)
        if (
            np.ma.isMaskedArray(raw)
            or np.shape(raw) != shape
            or np.asarray(raw).dtype.kind not in "fiu"
            or not np.isfinite(raw[~mask]).all()
        ):
            raise ValueError("Invalid labelled track values or responses")
        with np.errstate(over="ignore", invalid="ignore"):
            values = np.asarray(raw, dtype=float)
        if not np.isfinite(values[~mask]).all():
            raise ValueError("Unrepresentable active track response")
        return values, mask

    def sample(row):
        if (row.latitude is None) != (row.longitude is None):
            raise ValueError("Incomplete endpoint track coordinates")
        if row.latitude is not None:
            lat, lon = _angles(row.latitude), _angles(row.longitude)
            if (
                lat.shape != shape
                or lon.shape != shape
                or np.any(abs(lat.magnitude) > 90)
            ):
                raise ValueError("Invalid endpoint track coordinates")
        if row.values is None:
            if any(
                q is not None
                for q in (row.missing, row.responses, row.response_missing)
            ):
                raise ValueError("Gap cannot carry values or modes")
            return (np.full(shape, np.nan), np.ones(shape, bool)), (
                np.full(response_shape, np.nan),
                np.ones(response_shape, bool),
            )
        if row.latitude is None:
            raise ValueError("Observed endpoint needs its track coordinates")
        v, missing = field(row.values, row.missing, shape)
        j, flags = field(row.responses, row.response_missing, response_shape)
        if np.any(missing[:, None] & ~flags):
            raise ValueError("Response available at a missing nominal track node")
        return (v, missing), (j, flags)

    lhs, rhs = sample(left), sample(right)

    def interpolate(a, b):
        if w[0] == 0:
            return np.where(b[1], np.nan, b[0]), b[1].copy()
        if w[1] == 0:
            return np.where(a[1], np.nan, a[0]), a[1].copy()
        missing = a[1] | b[1]
        values = np.full(missing.shape, np.nan)
        with np.errstate(over="ignore", invalid="ignore"):
            values[~missing] = w[0] * a[0][~missing] + w[1] * b[0][~missing]
        if not np.isfinite(values[~missing]).all():
            raise ValueError("Unrepresentable interpolated track response")
        return values, missing

    values, missing = interpolate(lhs[0], rhs[0])
    responses, response_missing = interpolate(lhs[1], rhs[1])
    keep = ~response_missing.any(axis=1)
    with np.errstate(over="ignore", invalid="ignore"):
        projected = (responses[keep] * scale) @ factor
        valid = projected @ projected.T
    if not np.isfinite(valid).all() or np.any(
        (np.diag(valid) == 0) & np.any(projected != 0, axis=1)
    ):
        raise ValueError("Unrepresentable interpolated track covariance")
    covariance = np.full((len(ids), len(ids)), np.nan)
    covariance[np.ix_(keep, keep)] = valid
    return _InterpolatedTrackModes(
        (left, right),
        epochs,
        tuple(map(float, w)),
        ids,
        sources,
        values * unit,
        missing,
        responses * unit,
        response_missing,
        covariance * unit**2,
    )
