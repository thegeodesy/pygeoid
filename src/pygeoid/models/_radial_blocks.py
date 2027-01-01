"""Bounded rectangular slabs of gravitational radial derivatives."""

from typing import NamedTuple

import numpy as np
from thegeodesy import gravity, u
from thegeodesy.geometry import geodetic_to_geocentric
from thegeodesy.metrology import magnitude_in
from thegeodesy.numerics import longitude_count, synthesis
from thegeodesy.referencing import Epoch

from ._model import GravityModel
from ._radial_terms import _radial_terms
from ._regular_sampling import _radial_ring_sampling


class _RadialBlock(NamedTuple):
    ids: np.ndarray
    outward: u.Quantity
    curvature: u.Quantity
    missing: np.ndarray


def _values(quantity, unit):
    raw = magnitude_in(quantity, unit)
    x = np.asarray(raw)
    if np.ma.is_masked(raw) or x.dtype.kind not in "fiu" or not np.isfinite(x).all():
        raise ValueError("Expected finite real unmasked coordinates")
    return x


def _paired_radial(model, latitude, longitude, height, *, ellipsoid, block_size):
    """Use the shared degree factors and released paired synthesis."""
    geo = geodetic_to_geocentric(latitude, longitude, height, ellipsoid=ellipsoid)
    degree = np.arange(model.degree + 1)
    r = geo.radius
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        potential = (
            model.gm
            / r[:, None]
            * gravity.radial_factors(model.degree, r, reference_radius=model.radius)
        )
        derivatives = _radial_terms(degree, potential, r)
        return tuple(
            synthesis(
                model.coefficients,
                magnitude_in(geo.latitude, u.rad),
                magnitude_in(geo.longitude, u.rad),
                degree_weights=magnitude_in(terms, unit),
                block_size=block_size,
            )
            * unit
            for terms, unit in zip(derivatives, (u.m / u.s**2, u.s**-2), strict=True)
        )


def _radial_blocks(
    model,
    latitude,
    longitude,
    height,
    *,
    ellipsoid,
    frame,
    epoch,
    tide_system,
    mask,
    slab_size,
    block_size,
):
    """Yield bounded latitude slabs with original flattened node identities.

    Latitude and east longitude are exact geodetic angular axes in supplied
    order, and height is ellipsoidal: scalar, one value per latitude, or
    latitude-by-longitude. Mask is an explicit boolean matrix (True omits
    the node); omitted values are NaN even for an entirely omitted slab.
    The output arrays are one-dimensional in row-major order. The signed
    derivatives dV/dr (m/s²) and d²V/dr² (s⁻²) hold geocentric angles fixed,
    excluding rotation and normal field. Repeated seam nodes retain distinct
    IDs. Slab size bounds latitude rows; block size bounds paired active
    nodes per call. Complete regular unmasked rings use the existing radial
    ring helper, which may enlarge the internal longitude circle for
    underresolved degree. The caller remains responsible for the external
    potential model's physical domain and known body/frame/epoch/tide.
    """
    if not isinstance(model, GravityModel):
        raise TypeError("Expected GravityModel")
    y, x, h = (
        _values(latitude, u.deg),
        _values(longitude, u.deg),
        _values(height, u.m),
    )
    shape = (len(y), len(x)) if y.ndim == x.ndim == 1 else ()
    missing = np.asarray(mask)
    if (
        not shape
        or not all(shape)
        or np.any((y < -90) | (y > 90))
        or h.shape not in ((), (len(y),), shape)
        or np.ma.is_masked(mask)
        or missing.dtype != bool
        or missing.shape != shape
        or type(slab_size) is not int
        or slab_size < 1
        or type(block_size) is not int
        or block_size < 1
    ):
        raise ValueError("Invalid radial slab geometry or mask")
    if (
        model.frame is None
        or model.frame != frame
        or model.body != ellipsoid.body
        or tide_system not in ("zero-tide", "mean-tide", "tide-free")
        or model.tide_system != tide_system
        or not isinstance(epoch, Epoch)
        or epoch.shape
    ):
        raise ValueError("Incompatible radial slab conventions")
    ny, nx = shape
    lon = x * u.deg
    try:
        longitude_count(magnitude_in(lon, u.rad))
        regular = nx <= block_size
    except ValueError:
        regular = False
    # Height broadcasting gives a view, not a full coordinate mesh.
    h = np.broadcast_to(h[:, None] if h.ndim == 1 else h, shape)
    units = (u.m / u.s**2, u.s**-2)
    for first in range(0, ny, slab_size):
        stop = min(first + slab_size, ny)
        slab_mask = missing[first:stop].copy()
        slab_height = h[first:stop]
        ids = np.arange(first * nx, stop * nx)
        values = np.full((2, ids.size), np.nan)
        # Exact equality only; nearly equal heights are still paired sites.
        if (
            regular
            and not slab_mask.any()
            and np.all(slab_height == slab_height[:, :1])
        ):
            for local, d, dd in _radial_ring_sampling(
                model,
                y[first:stop] * u.deg,
                lon,
                slab_height[:, 0] * u.m,
                ellipsoid=ellipsoid,
                frame=frame,
                epoch=epoch,
                tide_system=tide_system,
                mask=slab_mask,
                block_size=block_size,
            ):
                for out, terms, unit in zip(values, (d, dd), units, strict=True):
                    out[local] = magnitude_in(terms, unit)
        else:
            active = np.flatnonzero(~slab_mask.ravel())
            for start in range(0, active.size, block_size):
                local = active[start : start + block_size]
                i, j = np.divmod(local, nx)
                terms = _paired_radial(
                    model,
                    y[first + i] * u.deg,
                    x[j] * u.deg,
                    slab_height[i, j] * u.m,
                    ellipsoid=ellipsoid,
                    block_size=block_size,
                )
                for out, z, unit in zip(values, terms, units, strict=True):
                    out[local] = magnitude_in(z, unit)
        flags = slab_mask.ravel()
        if not np.isfinite(values[:, ~flags]).all():
            raise FloatingPointError("Nonfinite active radial result")
        yield _RadialBlock(ids, values[0] * units[0], values[1] * units[1], flags)
