"""Physical sample alignment of monthly scalar maps without resampling."""

from dataclasses import dataclass
from fractions import Fraction
from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in

from ._low_degree import _valid_month
from ._model import _label


@dataclass(frozen=True)
class _MonthlyMap:
    """One month's scalar map on declared angular axes.

    Values and missing flags follow latitude-major, longitude-minor order.
    A gap supplies neither values nor flags, but declares its geometry.
    Height is a scalar or aligned length array. Cell registration requires
    explicit latitude bounds (south, north) and longitude bounds (west,
    east) for every corresponding axis entry, in angular units.
    """

    month: tuple[int, int]
    latitude: u.Quantity
    longitude: u.Quantity
    height: u.Quantity
    values: u.Quantity | None
    missing: np.ndarray | None
    latitude_bounds: u.Quantity | None = None
    longitude_bounds: u.Quantity | None = None


class _MapKey(NamedTuple):
    month: tuple[int, int]
    latitude_deg: float
    longitude_deg: Fraction
    height_m: float
    latitude_bounds_deg: tuple | None
    longitude_arc_deg: tuple | None


class _MapAlignment(NamedTuple):
    keys: tuple[_MapKey, ...]
    releases: tuple[str, str]
    body: str
    frame: str
    height_reference: str
    registration: str
    left: u.Quantity
    right: u.Quantity
    left_status: tuple
    right_status: tuple
    left_indices: tuple
    right_indices: tuple


def _numeric(value, unit, *, finite=True):
    if not isinstance(value, u.Quantity):
        raise TypeError("Expected explicit map units")
    raw = magnitude_in(value, unit)
    x = np.asarray(raw)
    if np.ma.is_masked(raw) or x.dtype.kind not in "fiu":
        raise ValueError("Expected real unmasked magnitudes")
    x = x.astype(float)
    if finite and not np.isfinite(x).all():
        raise ValueError("Expected finite coordinates")
    return x


def _angle(value):
    # Canonicalise decimal degree magnitudes without cancelling a small
    # longitude when subtracting a full turn in binary64.
    return Fraction(str(float(value)))


def _wrap(value):
    return _angle(value) % 360


def _cell_bounds(row, y, x):
    lat = _numeric(row.latitude_bounds, u.deg)
    lon = _numeric(row.longitude_bounds, u.deg)
    if lat.shape != (len(y), 2) or lon.shape != (len(x), 2):
        raise ValueError("Expected one pair of bounds per axis entry")
    if (
        np.any(lat[:, 0] < -90)
        or np.any(lat[:, 1] > 90)
        or np.any(lat[:, 0] >= y)
        or np.any(lat[:, 1] <= y)
    ):
        raise ValueError("Invalid latitude cell bounds")
    arcs = []
    for centre, (west, east) in zip(x, lon, strict=True):
        w, e = _angle(west), _angle(east)
        width = e - w
        if width < 0:
            width += 360
        offset = (_wrap(centre) - _wrap(west) + 360) % 360
        if not 0 < width <= 360 or not 0 < offset < width:
            raise ValueError("Invalid longitude cell bounds")
        arcs.append((_wrap(west), width))
    return tuple(map(tuple, lat)), tuple(arcs)


def _index(rows, unit, registration):
    result = {}
    months = set()
    for row in rows:
        if not isinstance(row, _MonthlyMap) or not _valid_month(row.month):
            raise ValueError("Expected a declared calendar month and map")
        if row.month in months:
            raise ValueError("Duplicate monthly map")
        months.add(row.month)
        y = _numeric(row.latitude, u.deg)
        x = _numeric(row.longitude, u.deg)
        h = _numeric(row.height, u.m)
        if (
            y.ndim != 1
            or x.ndim != 1
            or not y.size
            or not x.size
            or np.any(np.abs(y) > 90)
        ):
            raise ValueError("Invalid map axes")
        shape = len(y), len(x)
        if h.shape not in ((), shape):
            raise ValueError("Invalid map height shape")
        h = np.broadcast_to(h, shape)
        if registration == "cell":
            lat_bounds, lon_bounds = _cell_bounds(row, y, x)
        else:
            if row.latitude_bounds is not None or row.longitude_bounds is not None:
                raise ValueError("Nodal map cannot declare cell bounds")
            lat_bounds = (None,) * len(y)
            lon_bounds = (None,) * len(x)
        if row.values is None:
            if row.missing is not None:
                raise ValueError("Gap month cannot have a sample mask")
            z = np.full(shape, np.nan)
            statuses = np.full(shape, "gap", dtype=object)
        else:
            z = _numeric(row.values, unit, finite=False)
            mask = np.asarray(row.missing)
            if (
                z.shape != shape
                or mask.shape != shape
                or mask.dtype != bool
                or np.ma.is_masked(row.missing)
                or not np.isfinite(z[~mask]).all()
            ):
                raise ValueError("Invalid values or explicit missing mask")
            statuses = np.where(mask, "masked", "available")
        longitudes = tuple(_wrap(v) for v in x)
        for i, j in np.ndindex(shape):
            # All meridians of a scalar node at an exact pole coincide.
            longitude = (
                Fraction(0)
                if registration == "node" and abs(y[i]) == 90
                else longitudes[j]
            )
            key = _MapKey(
                row.month,
                y[i],
                longitude,
                h[i, j],
                lat_bounds[i],
                lon_bounds[j],
            )
            status = statuses[i, j]
            value = z[i, j] if status == "available" else np.nan
            if key in result:
                old_status, old_value, indices = result[key]
                if status != old_status or (
                    status == "available" and value != old_value
                ):
                    raise ValueError("Conflicting duplicate physical sample")
                indices.append((i, j))
            else:
                result[key] = status, value, [(i, j)]
    return result


def _align_monthly_maps(
    left,
    right,
    *,
    releases,
    bodies,
    frames,
    height_references,
    registrations,
    unit,
):
    """Join scalar map samples on explicit physical identities.

    Parameters
    ----------
    left, right : iterable of _MonthlyMap
        Observations from the two supplied releases. Each month may occur
        once per release. Reversed axes and cyclic aliases are supported.
    releases, bodies, frames, height_references : pair of str
        Ordered declarations for each map collection. Body, angular
        frame and vertical reference must agree; release labels need not.
    registrations : pair of {'node', 'cell'}
        Matching registration. Cell-centred maps require explicit bounds
        (directed longitude arc); equal centres are not sufficient.
    unit : pint.Unit
        Explicit compatible value unit for both sides.

    Returns
    -------
    _MapAlignment
        Stable union of canonical keys (left order then right-only),
        converted values, per-side statuses ('available', 'masked',
        'gap', 'absent') and original latitude/longitude indices for
        every alias. Values are NaN when not available. Height in metres
        is part of the key, so differing heights are not implicitly paired.

    Notes
    -----
    Coordinates compare exactly after ordinary unit conversion to degree
    or metre magnitudes. Longitude wraps by whole turns using decimal
    representations of degree magnitudes; no neighbourhood tolerance,
    interpolation, nearest-cell matching or implicit coordinate conversion.
    Conflicting duplicate values or masks within a release are rejected.
    The caller must establish compatible scalar physical quantity and
    reference definitions; no body, epoch, tide or unit is inferred.
    """
    declarations = tuple(
        tuple(pair)
        for pair in (releases, bodies, frames, height_references, registrations)
    )
    for pair in declarations:
        if len(pair) != 2:
            raise ValueError("Expected two map declarations")
        for label in pair:
            _label(label)
    releases, bodies, frames, height_references, registrations = declarations
    if (
        any(a != b for a, b in declarations[1:])
        or registrations[0] not in ("node", "cell")
        or not isinstance(unit, u.Unit)
    ):
        raise ValueError("Incompatible map convention or value unit")
    lmap = _index(left, unit, registrations[0])
    rmap = _index(right, unit, registrations[0])
    keys = tuple(dict.fromkeys((*lmap, *rmap)))

    def side(index):
        records = [index.get(k, ("absent", np.nan, ())) for k in keys]
        return (
            np.asarray([v for _, v, _ in records]) * unit,
            tuple(s for s, _, _ in records),
            tuple(tuple(i) for _, _, i in records),
        )

    lv, ls, li = side(lmap)
    rv, rs, ri = side(rmap)
    return _MapAlignment(
        keys,
        releases,
        bodies[0],
        frames[0],
        height_references[0],
        registrations[0],
        lv,
        rv,
        ls,
        rs,
        li,
        ri,
    )
