"""Area accounting for supplied fractional coverage on registered spherical cells."""

from collections.abc import Mapping, Set
from math import fsum
from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in

from ._basin_mean import _basin_mean
from ._model import _label


class _FractionalBasin(NamedTuple):
    cell_ids: tuple
    latitude_bounds: u.Quantity
    longitude_bounds: u.Quantity
    radius: u.Quantity
    frame: str
    body: str
    areas: u.Quantity
    fractions: np.ndarray
    basin_areas: u.Quantity
    total: u.Quantity
    weights: np.ndarray | None


def _real(value):
    if np.ma.isMaskedArray(value) or np.asarray(value).dtype.kind not in "fiu":
        raise ValueError("Expected explicit real magnitudes")
    array = np.asarray(value, dtype=float)
    if not np.isfinite(array).all():
        raise ValueError("Expected finite magnitudes")
    return array


def _angular(bounds):
    if not isinstance(bounds, u.Quantity) or bounds.units == u.dimensionless:
        raise TypeError("Explicit angular units required")
    _real(bounds.magnitude)
    return _real(magnitude_in(bounds, u.deg))


def _rectangles(latitude, longitude):
    if (
        latitude.ndim != 2
        or latitude.shape[1] != 2
        or longitude.shape != latitude.shape
        or np.any(np.abs(latitude) > 90)
        or np.any(np.abs(longitude) > 180)
        or np.any(latitude[:, 0] >= latitude[:, 1])
    ):
        raise ValueError("Expected ordered latitude and signed longitude bounds")
    result = []
    for (south, north), (west, east) in zip(latitude, longitude):
        if west < east:
            sectors = [(west, east)]
        else:
            sectors = [(west, 180), (-180, east)] if west > east else []
        sectors = [(w, e) for w, e in sectors if w < e]
        if not sectors:
            raise ValueError("Zero-width or ambiguous longitude interval")
        result.append(tuple((south, north, w, e) for w, e in sectors))
    return result


def _strips(rectangles, edges):
    """Return merged exact longitude intervals for each open latitude strip."""
    for south, north in zip(edges[:-1], edges[1:]):
        intervals = sorted(
            (w, e) for s, n, w, e in rectangles if s <= south and north <= n
        )
        merged = []
        for w, e in intervals:
            if merged and w < merged[-1][1]:
                raise ValueError("Overlapping physical cells")
            if merged and w == merged[-1][1]:
                merged[-1] = (merged[-1][0], e)
            else:
                merged.append((w, e))
        yield tuple(merged)


def _edges(rectangles):
    return sorted({v for s, n, _, _ in rectangles for v in (s, n)})


def _registration(cell_ids, latitude, longitude, radius):
    if isinstance(cell_ids, (str, bytes, Mapping, Set)) or np.ma.isMaskedArray(
        cell_ids
    ):
        raise ValueError("Expected ordered physical cell identifiers")
    ids = tuple(cell_ids)
    lat, lon = _angular(latitude), _angular(longitude)
    parts = _rectangles(lat, lon)
    if not ids or len(ids) != len(parts):
        raise ValueError("Expected one registered cell per identity")
    rectangles = [r for cell in parts for r in cell]
    tuple(_strips(rectangles, _edges(rectangles)))
    # Stable sine difference even for narrow polar caps.
    areas = []
    squared = radius * radius
    for cell in parts:
        south, north = cell[0][:2]
        pole_distance = min(
            ((90 - south) + (90 - north)) / 2,
            ((south + 90) + (north + 90)) / 2,
        )
        height = (
            2
            * np.sin(np.deg2rad(pole_distance))
            * np.sin(np.deg2rad((north - south) / 2))
        )
        width = np.deg2rad(fsum(e - w for _, _, w, e in cell))
        areas.append(squared * width * height)
    a = np.array(areas)
    if not np.isfinite(a).all() or np.any(a <= 0) or not np.isfinite(a.sum()):
        raise ValueError("Unrepresentable spherical area")
    # Validate the IDs with the existing basin support contract, even when
    # actual fractions are all zero.
    _basin_mean(
        np.ones(len(ids)) * u.dimensionless,
        a * u.m**2,
        np.ones(len(ids)),
        np.zeros(len(ids), bool),
        cell_ids=ids,
        minimum_coverage=0,
    )
    return ids, lat, lon, parts, a


def _result(registration, fractions, radius, frame, body):
    ids, lat, lon, _, a = registration
    covered = a * fractions
    if np.any((fractions > 0) & (covered == 0)):
        raise ValueError("Unrepresentable positive basin area")
    total = fsum(covered)
    return _FractionalBasin(
        ids,
        lat * u.deg,
        lon * u.deg,
        radius * u.m,
        frame,
        body,
        a * u.m**2,
        fractions.copy(),
        covered * u.m**2,
        total * u.m**2,
        covered / total if total else None,
    )


def _basin_fractions(
    cell_ids,
    latitude_bounds,
    longitude_bounds,
    fractions,
    *,
    radius,
    frame,
    body,
    parents=None,
    parent_for_cell=None,
):
    """Register already supplied basin fractions, optionally aggregating to parents.

    Latitude bounds are geocentric south/north; longitude bounds are eastward
    west/east, both with explicit angular units. Longitudes use [-180, 180]
    degrees; west > east crosses the antimeridian and [-180, 180] is the
    full circle. Boundaries are exact registrations, not sample centres.
    Shared boundaries (including polar points) have zero area. Regional
    registrations need not cover the globe, but interiors must be disjoint.
    Radius is a positive scalar length; frame and body are explicit labels.
    Fractions are one supplied dimensionless number in [0, 1] per cell, not
    inferred from membership, polygons or point observations.

    Parents, if provided, is (ordered IDs, latitude bounds, longitude bounds)
    in the same spherical convention. Each fine cell maps to one parent via
    parent_for_cell; child interiors must form an exact partition of every
    parent. Return (fine, coarse), with coarse None if no parents supplied.
    Areas are in m²; weights sum to one for nonempty basin coverage and are
    None for explicitly empty coverage. No field, gravity sign, ellipsoidal
    area, missing fraction, or unregistered region is inferred.

    Examples
    --------
    >>> fine, coarse = _basin_fractions(
    ...     ["cap"], [[0, 90]] * u.deg, [[-180, 180]] * u.deg,
    ...     [0.5], radius=1 * u.m, frame="F", body="Sphere",
    ... )
    >>> np.isclose(fine.total.m_as(u.m**2), np.pi)
    np.True_
    >>> fine.weights.tolist()
    [1.0]
    """
    for label in (frame, body):
        _label(label)
    if not isinstance(radius, u.Quantity):
        raise TypeError("Explicit radius units required")
    _real(radius.magnitude)
    r = _real(magnitude_in(radius, u.m))
    if r.ndim != 0 or r <= 0:
        raise ValueError("Expected a positive scalar radius")
    r = float(r)
    fine = _registration(cell_ids, latitude_bounds, longitude_bounds, r)
    if hasattr(fractions, "units"):
        raise ValueError("Expected dimensionless fractional magnitudes")
    f = _real(fractions)
    if f.shape != fine[-1].shape or np.any((f < 0) | (f > 1)):
        raise ValueError("Expected one fraction in [0, 1] per cell")
    result = _result(fine, f, r, frame, body)
    if parents is None and parent_for_cell is None:
        return result, None
    if parents is None or not isinstance(parent_for_cell, Mapping):
        raise ValueError("Require declared parent geometry and mapping")
    coarse = _registration(*parents, r)
    ids, _, _, parts, areas = fine
    pids, _, _, pparts, pa = coarse
    if set(parent_for_cell) != set(ids) or set(parent_for_cell.values()) != set(pids):
        raise ValueError("Incomplete or unknown parent mapping")
    groups = {key: [] for key in pids}
    for i, key in enumerate(ids):
        groups[parent_for_cell[key]].append(i)
    pf = []
    for key, parent, area in zip(pids, pparts, pa):
        group = groups[key]
        children = [rect for i in group for rect in parts[i]]
        edges = _edges(children + list(parent))
        if tuple(_strips(children, edges)) != tuple(_strips(parent, edges)):
            raise ValueError("Children do not partition declared parent geometry")
        included = fsum(areas[i] * f[i] for i in group)
        if not np.isclose(fsum(areas[i] for i in group), area, rtol=3e-14, atol=0):
            raise ValueError("Unrepresentable partition area closure")
        fraction = min(included / area, 1.0)
        if included > 0 and fraction == 0:
            raise ValueError("Unrepresentable positive parent fraction")
        pf.append(fraction)
    return result, _result(coarse, np.array(pf), r, frame, body)
