"""Paired monthly track contrasts from shared signed map modes."""

from collections.abc import Mapping
from typing import NamedTuple

import numpy as np
from thegeodesy import u

from pygeoid.models._gravity import _ids

from ._spectrum_responses import _source_factor
from ._track_responses import _angles, _track_responses, _TrackMonth


class _TrackContrast(NamedTuple):
    samples: tuple[_TrackMonth, ...]
    pairs: tuple[tuple[str, str], ...]
    sources: tuple[str, ...]
    values: u.Quantity
    missing: np.ndarray
    responses: u.Quantity
    response_missing: np.ndarray
    covariance: u.Quantity


def _track_contrasts(
    rows,
    *,
    latitudes,
    longitudes,
    fixed,
    moving_ids,
    tracks,
    registration,
    periodic,
    unit,
    source_names,
    modes,
    source_covariance,
):
    """Form moving-minus-fixed contrasts with explicitly shared errors.

    Parameters
    ----------
    rows, latitudes, longitudes, registration, periodic, unit :
        Monthly map inputs and sampling declarations of _track_responses.
    fixed : tuple
        Ordered fixed IDs, latitudes and longitudes, in angle units.
    moving_ids : sequence of str
        Ordered moving IDs, distinct from the fixed IDs. Pair each moving
        ID with the fixed ID at the same position in their declarations.
    tracks : mapping
        Each month maps to (moving IDs, latitude, longitude) or None for
        a gap, as for _track_responses. Locations may coincide.
    source_names, modes :
        Ordered source names and monthly signed map perturbations, as
        for _track_responses. Modes are reused, not independently sampled
        stochastic sources, at each location.
    source_covariance : array_like
        Explicit dimensionless covariance of the ordered source amplitudes.

    Returns
    -------
    _TrackContrast
        Samples retain both location identities, pairs list fixed then
        moving ID, and arrays have month-major then pair order (response
        columns follow source_names). Covariance is over flattened
        month/pair rows. Absent maps, missing endpoints and unknown modes
        are not treated as zero: unavailable covariance rows and columns
        are NaN. Coincident known samples cancel exactly.

    Notes
    -----
    The input sampling geometry and masks govern both nominal and signed
    fields. This operation does not infer independence, estimate unknown
    responses, or interpolate across dates.

    Examples
    --------
    >>> rows = [("Jan", [[1, 3], [1, 3]]*u.m, [[False]*2]*2)]
    >>> fixed = (("f",), [0]*u.deg, [0]*u.deg)
    >>> tracks = {"Jan": (("m",), [0]*u.deg, [1]*u.deg)}
    >>> modes = {"Jan": {"s": ([[2, 2], [2, 2]]*u.m, [[False]*2]*2)}}
    >>> out = _track_contrasts(
    ...     rows, latitudes=[0, 1]*u.deg, longitudes=[0, 1]*u.deg,
    ...     fixed=fixed, moving_ids=("m",), tracks=tracks, registration="node",
    ...     periodic=False, unit=u.m, source_names=("s",), modes=modes,
    ...     source_covariance=[[1]])
    >>> out.values.magnitude.tolist(), out.covariance.magnitude.tolist()
    ([[2.0]], [[0.0]])
    """
    fixed_ids, fixed_lat, fixed_lon = fixed
    fixed_ids, moving_ids, sources = map(_ids, (fixed_ids, moving_ids, source_names))
    n = len(fixed_ids)
    if (
        n != len(moving_ids)
        or set(fixed_ids) & set(moving_ids)
        or not isinstance(tracks, Mapping)
    ):
        raise ValueError("Expected distinct paired track identities")
    fixed_lat, fixed_lon = map(_angles, (fixed_lat, fixed_lon))
    if fixed_lat.shape != (n,) or fixed_lon.shape != (n,):
        raise ValueError("Invalid fixed track coordinates")
    ids = fixed_ids + moving_ids
    combined = {}
    for month, location in tracks.items():
        if location is None:
            combined[month] = None
            continue
        labels, lat, lon = location
        if _ids(labels) != moving_ids:
            raise ValueError("Mismatched moving track identity order")
        lat, lon = map(_angles, (lat, lon))
        if lat.shape != (n,) or lon.shape != (n,):
            raise ValueError("Invalid moving track coordinates")
        combined[month] = (
            ids,
            np.concatenate((fixed_lat.magnitude, lat.magnitude)) * u.deg,
            np.concatenate((fixed_lon.magnitude, lon.magnitude)) * u.deg,
        )
    raw = np.asarray(source_covariance)
    if (
        np.ma.isMaskedArray(source_covariance)
        or hasattr(source_covariance, "units")
        or raw.dtype.kind not in "fiu"
        or raw.shape != (len(sources),) * 2
        or not np.isfinite(raw).all()
    ):
        raise ValueError("Expected explicit finite source covariance")
    scale, factor = _source_factor(raw.astype(float))
    samples = tuple(
        _track_responses(
            rows,
            latitudes=latitudes,
            longitudes=longitudes,
            tracks=combined,
            ids=ids,
            registration=registration,
            periodic=periodic,
            unit=unit,
            source_names=sources,
            modes=modes,
        )
    )
    shape = (len(samples), n)
    values = np.full(shape, np.nan)
    missing = np.ones(shape, dtype=bool)
    response = np.full((*shape, len(sources)), np.nan)
    response_missing = np.ones(response.shape, dtype=bool)
    with np.errstate(over="ignore", invalid="ignore"):
        for i, sample in enumerate(samples):
            if sample.values is None:
                continue
            missing[i] = sample.missing[:n] | sample.missing[n:]
            response_missing[i] = (
                sample.response_missing[:n] | sample.response_missing[n:]
            )
            v = sample.values.m_as(unit)
            r = sample.responses.m_as(unit)
            values[i] = np.where(missing[i], np.nan, v[n:] - v[:n])
            response[i] = np.where(response_missing[i], np.nan, r[n:] - r[:n])
        if (
            not np.isfinite(values[~missing]).all()
            or not np.isfinite(response[~response_missing]).all()
        ):
            raise ValueError("Unrepresentable track contrast")
        keep = ~response_missing.any(axis=-1).ravel()
        projected = (response.reshape(-1, len(sources))[keep] * scale) @ factor
        cov = projected @ projected.T
    if not np.isfinite(cov).all() or np.any(
        (np.diag(cov) == 0) & np.any(projected != 0, axis=1)
    ):
        raise ValueError("Unrepresentable track covariance")
    covariance = np.full((keep.size, keep.size), np.nan)
    covariance[np.ix_(keep, keep)] = cov
    return _TrackContrast(
        samples,
        tuple(zip(fixed_ids, moving_ids, strict=True)),
        sources,
        values * unit,
        missing,
        response * unit,
        response_missing,
        covariance * unit**2,
    )
