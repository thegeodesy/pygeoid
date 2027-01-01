"""Density on an explicitly prescribed spherical reference, not mass."""

from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in

from ._model import _constant, _label
from ._surface_samples import _surface_samples


def _density_field(
    coefficients,
    latitude,
    longitude,
    *,
    density_unit,
    radius,
    body,
    frame,
    ids,
    mask,
    block_size,
):
    """Evaluate 4pi real density coefficients in kg/m³ on the given sphere."""
    _label(body)
    _label(frame)
    r = _constant(radius, u.m)
    ids, values, missing, mean = _surface_samples(
        coefficients,
        latitude,
        longitude,
        density_unit,
        u.kg / u.m**3,
        ids,
        mask,
        block_size,
    )
    return ids, values, missing, r, body, frame, mean


class _DensityBlock(NamedTuple):
    ids: tuple[str, ...]
    latitude: u.Quantity
    longitude: u.Quantity
    values: u.Quantity
    mask: np.ndarray
    radius: u.Quantity
    body: str
    frame: str
    longitude_bounds: tuple[float, float]
    mean: u.Quantity


def _density_grid(
    coefficients,
    latitude,
    longitude,
    *,
    density_unit,
    radius,
    body,
    frame,
    longitude_bounds,
    mask,
    block_size,
    complete,
):
    """Yield bounded row-major angular density blocks without a full mesh.

    Axes are monotonic spherical latitude and east longitude quantities.
    Declare longitude bounds in degrees, with no repeated seam. Complete
    refers to the harmonic support, not the sample coverage: masked grid
    nodes remain missing and never enter an estimated grid mean. The
    spherical mean is the supplied C00 in kg/m³ for every block.
    """
    if complete is not True:
        raise ValueError("Explicit complete harmonic support required")
    if type(block_size) is not int or block_size <= 0:
        raise ValueError("Expected positive block size")

    def axis(q):
        raw = magnitude_in(q, u.deg)
        x = np.asarray(raw)
        if (
            np.ma.is_masked(raw)
            or x.dtype.kind not in "fiu"
            or x.ndim != 1
            or not x.size
            or not np.isfinite(x).all()
        ):
            raise ValueError("Expected finite unmasked spherical axis")
        x = x.astype(float, copy=False)
        difference = np.diff(x)
        if not (np.all(difference > 0) or np.all(difference < 0)):
            raise ValueError("Expected monotonic axis without duplicates")
        return x

    y, x = axis(latitude), axis(longitude)
    bounds = np.asarray(longitude_bounds)
    if (
        np.ma.is_masked(longitude_bounds)
        or hasattr(longitude_bounds, "units")
        or bounds.dtype.kind not in "fiu"
        or bounds.shape != (2,)
        or not np.isfinite(bounds).all()
    ):
        raise ValueError("Expected longitude bounds in degrees")
    west, east = map(float, bounds)
    if (
        not 0 < east - west <= 360
        or np.any((y < -90) | (y > 90))
        or np.any((x < west) | (x > east))
    ):
        raise ValueError("Axis outside declared spherical bounds")
    if np.isclose(abs(x[-1] - x[0]), 360, rtol=0, atol=8 * np.spacing(360.0)):
        raise ValueError("Repeated longitude seam")
    if np.ma.is_masked(mask):
        raise ValueError("Ambiguous grid mask")
    mask = np.asarray(mask)
    if mask.shape != (len(y), len(x)) or mask.dtype != bool:
        raise ValueError("Invalid grid mask")
    for start in range(0, len(y) * len(x), block_size):
        flat = np.arange(start, min(start + block_size, len(y) * len(x)))
        i, j = np.divmod(flat, len(x))
        lat, lon = y[i] * u.deg, x[j] * u.deg
        ids, values, missing, r, b, f, mean = _density_field(
            coefficients,
            lat,
            lon,
            density_unit=density_unit,
            radius=radius,
            body=body,
            frame=frame,
            ids=tuple(map(str, flat)),
            mask=mask[i, j],
            block_size=block_size,
        )
        yield _DensityBlock(ids, lat, lon, values, missing, r, b, f, (west, east), mean)
