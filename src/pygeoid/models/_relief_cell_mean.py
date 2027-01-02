"""Spherical support means of explicitly registered relief surfaces."""

from math import fsum
from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in
from thegeodesy.referencing.heights import VerticalReference

from ._topographic_samples import _sample_mask, _topographic_samples


class _ReliefCellMean(NamedTuple):
    heights: u.Quantity
    missing: np.ndarray
    coverage: np.ndarray
    area: u.Quantity
    represented_area: u.Quantity
    reference: VerticalReference


def _real(value, unit):
    raw = magnitude_in(value, unit)
    if np.ma.isMaskedArray(raw) or np.asarray(raw).dtype.kind not in "fiu":
        raise ValueError("Expected real quantities and separate missing flags")
    return np.asarray(raw, dtype=float)


def _latitude_integrals(south, north):
    """Return sine difference and weighted latitude offset from midpoint."""
    half = np.deg2rad(north - south) / 2
    distance = np.deg2rad(min(90 - north, 90 + south)) + half
    # Factor the sine difference to retain very small polar cap areas.
    area = 2 * np.sin(distance) * np.sin(half)
    # 1 - h*cot(h), with a series for the cancellation-prone small h.
    if half < 0.01:
        h2 = half**2
        correction = h2 * (1 / 3 + h2 * (1 / 45 + 2 * h2 / 945))
    else:
        correction = 1 - half / np.tan(half)
    offset = -np.sign(south + north) * np.cos(distance) / np.sin(distance)
    return area, np.rad2deg(offset * correction)


def _intersections(edges, lo, hi):
    first = max(0, np.searchsorted(edges, lo, side="right") - 1)
    last = min(len(edges) - 1, np.searchsorted(edges, hi, side="left"))
    for i in range(first, last):
        a, b = max(lo, edges[i]), min(hi, edges[i + 1])
        if a < b:
            yield i, a, b


def _longitude_pieces(west, east, origin, periodic):
    if not periodic:
        return ((west, east),)
    width = east - west
    start = (west - origin) % 360 + origin
    stop = start + width
    seam = origin + 360
    pieces = ((start, stop),) if stop <= seam else ((start, seam), (origin, stop - 360))
    if not np.isclose(fsum(b - a for a, b in pieces), width, rtol=2e-13, atol=0):
        raise ValueError("Unrepresentable wrapped longitude interval")
    return pieces


def _relief_cell_mean(
    latitudes,
    longitudes,
    heights,
    latitude_bounds,
    longitude_bounds,
    *,
    registration,
    periodic,
    missing,
    vertical_reference,
    radius,
    minimum_coverage=1.0,
):
    r"""Average registered terrain over explicitly bounded spherical cells.

    Parameters
    ----------
    latitudes, longitudes : pint.Quantity
        Source latitude and unwrapped east-longitude edges in angular units,
        either increasing or decreasing. These are also sample nodes for
        'node' registration. The coordinates are spherical latitudes.
    heights : pint.Quantity
        Length grid, in source axis order. For 'pixel' registration supply
        one constant per source cell; for 'node' supply one per edge
        intersection, defining a piecewise bilinear surface in the angles.
    latitude_bounds, longitude_bounds : pint.Quantity
        Aligned arrays of shape (n, 2), with increasing south/north and
        west/east bounds per requested cell. Unwrap e.g. 170° to 190°;
        each longitude interval may span at most one turn.
    registration : {'pixel', 'node'}
        Explicit constant-cell or bilinear-node representation.
    periodic : bool
        True only for a full 360° source longitude extent; duplicate
        nodal seam samples must agree. Wrapped target requests then
        intersect both sides of the seam. Regional nonperiodic queries
        must use the same unwrapped coordinate branch as the source.
    missing : array_like of bool
        Source heights missing on the corresponding registration.
        Any missing corner excludes the entire bilinear source cell.
    vertical_reference : VerticalReference
        Declared original height reference, returned unchanged.
    radius : pint.Quantity
        Positive scalar radius of the spherical area measure.
    minimum_coverage : float, optional
        Required fraction of each requested cell with valid relief.
        Default 1 requires complete coverage, including outside-source
        gaps. Lower thresholds opt into a mean over represented area.

    Returns
    -------
    _ReliefCellMean
        Heights in metres (NaN where missing), Boolean missing flags,
        represented area fractions, requested and represented areas in
        square metres, and the unchanged vertical reference.

    Notes
    -----
    Integrate with surface element :math:`R^2\cos\phi\,d\phi\,d\lambda`.
    A bilinear field averaged over a rectangular intersection equals the
    field at its cosine-weighted mean latitude and arithmetic mean
    longitude. Combine intersection means by their spherical areas.
    This is not interpolation at the target centre and not ellipsoidal
    area, relief surface area, an effective evaluation height or a datum
    conversion. No coverage gap contributes a zero height.

    Examples
    --------
    >>> result = _relief_cell_mean(
    ...     [0, 10]*u.deg, [0, 20]*u.deg, [[3]]*u.m,
    ...     [[1, 9]]*u.deg, [[2, 18]]*u.deg,
    ...     registration="pixel", periodic=False, missing=[[False]],
    ...     vertical_reference=VerticalReference("orthometric", "G", "zero-tide"),
    ...     radius=6371*u.km)
    >>> result.heights.m_as(u.m).tolist(), result.coverage.tolist()
    ([3.0], [1.0])
    """
    if (
        registration not in ("pixel", "node")
        or type(periodic) is not bool
        or not isinstance(vertical_reference, VerticalReference)
        or np.ndim(minimum_coverage)
        or np.asarray(minimum_coverage).dtype.kind not in "fiu"
        or hasattr(minimum_coverage, "units")
        or not 0 <= minimum_coverage <= 1
    ):
        raise ValueError("Invalid registration, reference or coverage policy")
    y, x = (_real(a, u.deg) for a in (latitudes, longitudes))
    ty, tx = (_real(a, u.deg) for a in (latitude_bounds, longitude_bounds))
    z, r = _real(heights, u.m), _real(radius, u.m)
    if (
        y.ndim != 1
        or x.ndim != 1
        or min(len(y), len(x)) < 2
        or ty.ndim != 2
        or ty.shape[1:] != (2,)
        or tx.shape != ty.shape
        or any(not np.isfinite(a).all() for a in (y, x, ty, tx, r))
        or np.any(abs(y) > 90)
        or np.any(abs(ty) > 90)
        or np.any(ty[:, 0] >= ty[:, 1])
        or np.any(tx[:, 0] >= tx[:, 1])
        or np.any(tx[:, 1] - tx[:, 0] > 360)
        or r.ndim
        or r <= 0
    ):
        raise ValueError("Invalid source or requested cell geometry")
    shape = (len(y), len(x)) if registration == "node" else (len(y) - 1, len(x) - 1)
    if z.shape != shape:
        raise ValueError("Invalid registered height shape")
    mask = _sample_mask(missing, shape)
    if not np.isfinite(z[~mask]).all():
        raise ValueError("Unmasked nonfinite terrain")
    if y[0] > y[-1]:
        y, z, mask = y[::-1], z[::-1], mask[::-1]
    if x[0] > x[-1]:
        x, z, mask = x[::-1], z[:, ::-1], mask[:, ::-1]
    span = x[-1] - x[0]
    if (
        np.any(np.diff(y) <= 0)
        or np.any(np.diff(x) <= 0)
        or span > 360
        or periodic != (span == 360)
    ):
        raise ValueError("Invalid source axes or periodic extent")
    if registration == "node":
        # Reuse the existing nodal validation (including pole and seam
        # equality). Empty query arrays avoid any centre sampling.
        _topographic_samples(
            y * u.deg,
            x * u.deg,
            z * u.m,
            [] * u.deg,
            [] * u.deg,
            registration="node",
            periodic=periodic,
            missing=mask,
        )

    values, coverage = np.full(len(ty), np.nan), np.zeros(len(ty))
    areas, represented = np.zeros(len(ty)), np.zeros(len(ty))
    for k, ((south, north), (west, east)) in enumerate(zip(ty, tx, strict=True)):
        area = _latitude_integrals(south, north)[0] * np.deg2rad(east - west)
        if not np.isfinite(area) or area <= 0:
            raise ValueError("Unrepresentable target cell solid angle")
        complete = (
            south >= y[0]
            and north <= y[-1]
            and (periodic or (west >= x[0] and east <= x[-1]))
        )
        pieces = []
        longitude_pieces = _longitude_pieces(west, east, x[0], periodic)
        for i, a, b in _intersections(y, south, north):
            strip, offset = _latitude_integrals(a, b)
            p = ((a - y[i]) + (b - a) / 2 + offset) / (y[i + 1] - y[i])
            for left, right in longitude_pieces:
                for j, c, d in _intersections(x, left, right):
                    weight = strip * np.deg2rad(d - c)
                    if weight <= 0:
                        raise ValueError("Unrepresentable intersection solid angle")
                    if registration == "pixel":
                        invalid = mask[i, j]
                        height = z[i, j]
                    else:
                        invalid = mask[i : i + 2, j : j + 2].any()
                        q = ((c - x[j]) + (d - c) / 2) / (x[j + 1] - x[j])
                        height = (
                            (
                                (1 - p) * ((1 - q) * z[i, j] + q * z[i, j + 1])
                                + p * ((1 - q) * z[i + 1, j] + q * z[i + 1, j + 1])
                            )
                            if not invalid
                            else np.nan
                        )
                    if invalid:
                        complete = False
                    else:
                        if not np.isfinite(height):
                            raise ValueError("Unrepresentable relief intersection mean")
                        pieces.append((weight, height))
        valid = fsum(w for w, _ in pieces)
        # A complete tiling sums to the target's solid angle. The small
        # relative rounding envelope admits accumulated binary64 cartesian
        # splitting error, not actual missing area (tracked separately).
        if (complete and not np.isclose(valid, area, rtol=2e-13, atol=0)) or (
            valid > area and not np.isclose(valid, area, rtol=2e-13, atol=0)
        ):
            raise ValueError("Unrepresentable intersection coverage")
        areas[k], represented[k] = area, area if complete else min(area, valid)
        coverage[k] = 1.0 if complete else min(1.0, valid / area)
        if valid and (
            complete or (minimum_coverage < 1 and coverage[k] >= minimum_coverage)
        ):
            values[k] = fsum((w / valid) * h for w, h in pieces)
            if not np.isfinite(values[k]):
                raise ValueError("Unrepresentable relief cell mean")
    with np.errstate(over="ignore", under="ignore"):
        areas = (areas * r) * r
        physical = (represented * r) * r
    if (
        not np.isfinite(areas).all()
        or np.any(areas <= 0)
        or not np.isfinite(physical).all()
        or np.any((represented > 0) & (physical == 0))
    ):
        raise ValueError("Unrepresentable spherical cell area")
    return _ReliefCellMean(
        values * u.m,
        np.isnan(values),
        coverage,
        areas * u.m**2,
        physical * u.m**2,
        vertical_reference,
    )
