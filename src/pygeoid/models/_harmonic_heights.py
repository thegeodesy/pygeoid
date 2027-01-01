"""Paired unweighted angular synthesis with explicit height units."""

from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid, geodetic_to_geocentric
from thegeodesy.metrology import magnitude_in
from thegeodesy.numerics import Harmonics

from ._surface_samples import _surface_samples


def _harmonic_heights(
    coefficients, latitude, longitude, *, unit, ids, missing, block_size
):
    """Return labelled metre heights, without any gravitational scaling."""
    ids, values, mask, _ = _surface_samples(
        coefficients, latitude, longitude, unit, u.m, ids, missing, block_size
    )
    return ids, values, mask


class _ReliefBlock(NamedTuple):
    ids: tuple[str, ...]
    row: np.ndarray
    column: np.ndarray
    ellipsoid: Ellipsoid
    geodetic_latitude: u.Quantity
    geocentric_latitude: u.Quantity
    longitude: u.Quantity
    height: u.Quantity
    missing: np.ndarray


def _rectangular_harmonic_heights(
    coefficients, latitude, longitude, *, unit, ellipsoid, missing, block_size
):
    """Yield labelled bounded relief blocks on an explicit ellipsoid.

    Latitude and east longitude are one-dimensional geodetic axes.
    Convert each paired node at zero ellipsoidal height to geocentric
    latitude before angular synthesis. Heights are returned in metres,
    independently of radius, GM or gravity. Preserve original row/column
    indices, reference surface, both latitudes, meridian and mask.
    The caller supplies its complete Boolean missing grid; at most
    block_size coordinate pairs are constructed at a time.
    """
    if not isinstance(coefficients, Harmonics) or coefficients.degree > 2190:
        raise ValueError("Surface synthesis supports degrees through 2190")
    if not isinstance(ellipsoid, Ellipsoid):
        raise TypeError("Specify a reference ellipsoid")
    if not isinstance(unit, u.Unit):
        raise TypeError("Expected a coefficient unit")
    magnitude_in(1 * unit, u.m)

    def axis(value):
        raw = magnitude_in(value, u.rad)
        if (
            np.ma.is_masked(raw)
            or np.asarray(raw).dtype.kind not in "fiu"
            or np.ndim(raw) != 1
            or not np.size(raw)
            or not np.isfinite(raw).all()
        ):
            raise ValueError("Expected finite unmasked angular axes")
        return np.asarray(raw)

    lat, lon = axis(latitude), axis(longitude)
    mask = np.asarray(missing)
    if (
        np.any(np.abs(lat) > np.pi / 2)
        or np.ma.is_masked(missing)
        or mask.dtype != bool
        or mask.shape != (len(lat), len(lon))
        or type(block_size) is not int
        or block_size <= 0
    ):
        raise ValueError("Invalid rectangular relief geometry")
    count = len(lat) * len(lon)
    for start in range(0, count, block_size):
        index = np.arange(start, min(start + block_size, count))
        row, column = np.divmod(index, len(lon))
        phi, lam = lat[row] * u.rad, lon[column] * u.rad
        geometry = geodetic_to_geocentric(phi, lam, 0 * u.m, ellipsoid=ellipsoid)
        labels, height, flags = _harmonic_heights(
            coefficients,
            geometry.latitude,
            geometry.longitude,
            unit=unit,
            ids=tuple(map(str, index)),
            missing=mask[row, column],
            block_size=block_size,
        )
        yield _ReliefBlock(
            labels,
            row,
            column,
            ellipsoid,
            phi,
            geometry.latitude,
            geometry.longitude,
            height,
            flags,
        )
