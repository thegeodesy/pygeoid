"""Signed monthly map responses at explicitly moving labelled sites."""

from collections.abc import Mapping
from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in

from pygeoid.models._gravity import _ids
from pygeoid.models._low_degree import _valid_month
from pygeoid.models._monthly_points import _monthly_points


class _TrackMonth(NamedTuple):
    month: str | tuple[int, int]
    ids: tuple[str, ...]
    sources: tuple[str, ...]
    latitude: u.Quantity | None
    longitude: u.Quantity | None
    values: u.Quantity | None
    missing: np.ndarray | None
    responses: u.Quantity | None
    response_missing: np.ndarray | None


def _angles(value):
    raw = magnitude_in(value, u.deg)
    x = np.asarray(raw)
    if (
        np.ma.isMaskedArray(raw)
        or x.ndim != 1
        or x.dtype.kind not in "fiu"
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected finite unmasked angular coordinates")
    with np.errstate(over="ignore", invalid="ignore"):
        result = x.astype(float)
    if not np.isfinite(result).all():
        raise ValueError("Unrepresentable angular coordinates")
    return result * u.deg


def _mask(value, shape):
    x = np.asarray(value)
    if np.ma.isMaskedArray(value) or x.dtype != bool or x.shape != shape:
        raise ValueError("Expected an explicit aligned map mask")
    return x


def _track_responses(
    rows,
    *,
    latitudes,
    longitudes,
    tracks,
    ids,
    registration,
    periodic,
    unit,
    source_names,
    modes,
):
    """Sample nominal monthly maps and signed map responses on actual tracks.

    Parameters
    ----------
    rows : iterable
        Existing monthly map tuples (month, height grid, Boolean mask).
        None for both grid and mask denotes a gap.
    latitudes, longitudes : pint.Quantity
        Common ordered nodal axes, in angle units, for every map and mode.
    tracks : mapping
        Each month maps to (ordered site IDs, latitude, east longitude)
        in explicit angle units. Site IDs must match ids exactly, while
        coordinates may change each month. For a gap, track may be None.
    ids : sequence of str
        Distinct evaluation labels in desired order.
    registration : {'node'}
        Existing point sampler registration.
    periodic : bool
        Explicit periodicity including the duplicate source seam when True.
    unit : pint.Unit
        Output length unit for nominal height and signed responses.
    source_names : sequence of str
        Ordered unique named source directions. Repeated names across
        months represent the same source, not independent errors.
    modes : mapping
        Each observed month maps every source name to (signed map
        perturbation, Boolean missing mask). Mode maps must have the same
        grid axes and row/column order as the nominal maps. Explicit zero
        maps declare zero response; missing sources are not inferred zero.
        No modes for gap months. A mode's mask is combined with its
        nominal map's mask before interpolation.

    Yields
    ------
    _TrackMonth
        Original month and site/source order, actual requested track
        coordinates in degrees, nominal values and mask, signed responses
        and their individual masks (site by source). Missing values are
        NaN alongside True masks, not zero. Gap months have None nominal
        and response arrays and masks.

    Notes
    -----
    With fixed target coordinates within each month, nodal interpolation
    is linear in the supplied map perturbation. Use exactly the nominal
    point sampler for every signed mode and that month's actual
    coordinates. Weights can change as the site moves; periodic wrapping
    and zero-weight missing corners follow the existing sampler. Additional
    missing mode corners may make a response unavailable even where the
    nominal value is known. No derivative with respect to uncertain target
    coordinates, no interpolation across months, no covariance or
    independence assumption is inferred. Process one month at a time;
    consume to exhaustion to check completeness of the month mappings.

    Examples
    --------
    >>> ids = ("p",)
    >>> rows = [("Jan", [[2, 2], [2, 2]]*u.m, [[False]*2]*2)]
    >>> track = {"Jan": (ids, [.5]*u.deg, [.5]*u.deg)}
    >>> modes = {"Jan": {"shared": ([[1, 1], [1, 1]]*u.m, [[False]*2]*2)}}
    >>> result, = _track_responses(
    ...     rows, latitudes=[0, 1]*u.deg, longitudes=[0, 1]*u.deg,
    ...     tracks=track, ids=ids, registration="node", periodic=False,
    ...     unit=u.m, source_names=("shared",), modes=modes)
    >>> result.responses.magnitude.tolist()
    [[1.0]]
    """
    ids = _ids(ids)
    sources = _ids(source_names)
    if (
        not isinstance(tracks, Mapping)
        or not isinstance(modes, Mapping)
        or registration != "node"
        or type(periodic) is not bool
        or not isinstance(unit, u.Unit)
    ):
        raise ValueError("Expected explicit track, mode and sampling declarations")
    magnitude_in(1 * unit, u.m)
    latitudes, longitudes = map(_angles, (latitudes, longitudes))
    shape = (len(latitudes), len(longitudes))
    if min(shape) < 2:
        raise ValueError("Expected at least two nodes along each map axis")
    seen = set()
    live = set()
    for month, values, missing in rows:
        if not (_valid_month(month) or isinstance(month, str) and month.strip()):
            raise ValueError("Expected a month label")
        if month in seen or month not in tracks:
            raise ValueError("Duplicate month or missing track declaration")
        seen.add(month)
        location = tracks[month]
        lat = lon = None
        if location is not None:
            labels, latitude, longitude = location
            if _ids(labels) != ids:
                raise ValueError("Mismatched track site order")
            lat, lon = map(_angles, (latitude, longitude))
            if lat.shape != (len(ids),) or lon.shape != lat.shape:
                raise ValueError("Invalid track coordinates")
        if values is None:
            if missing is not None or month in modes:
                raise ValueError("Gap month cannot have maps or modes")
            yield _TrackMonth(month, ids, sources, lat, lon, None, None, None, None)
            continue
        if (
            location is None
            or month not in modes
            or not isinstance(modes[month], Mapping)
            or set(modes[month]) != set(sources)
        ):
            raise ValueError(
                "Expected track and every declared source for observed month"
            )
        live.add(month)
        nominal_mask = _mask(missing, shape)

        def sample(field, mask):
            ((_, _, value, absent),) = _monthly_points(
                [(month, field, mask)],
                latitudes=latitudes,
                longitudes=longitudes,
                latitude=lat,
                longitude=lon,
                ids=ids,
                registration=registration,
                periodic=periodic,
                unit=unit,
            )
            return value, absent

        nominal, absent = sample(values, nominal_mask)
        response, flags = [], []
        for key in sources:
            field, mode_mask = modes[month][key]
            if field is None:
                raise ValueError("Unknown source map is not a zero perturbation")
            value, invalid = sample(field, nominal_mask | _mask(mode_mask, shape))
            response.append(value.m_as(unit))
            flags.append(invalid)
        yield _TrackMonth(
            month,
            ids,
            sources,
            lat,
            lon,
            nominal,
            absent,
            np.column_stack(response) * unit,
            np.column_stack(flags),
        )
    if set(tracks) != seen or set(modes) != live:
        raise ValueError("Unexpected track or mode month")
