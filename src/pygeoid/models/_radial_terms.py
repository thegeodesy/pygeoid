"""Radial derivatives of supplied degree potentials."""

from math import fsum
from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.fields import FieldSites
from thegeodesy.metrology import magnitude_in

from ._gravity import _ids


def _radial_terms(degree, potential, radius):
    """Return outward first and second derivatives by degree, excluding spin."""
    if hasattr(degree, "units"):
        raise ValueError("Expected dimensionless degree labels")
    n = np.asarray(degree)
    v = magnitude_in(potential, u.m**2 / u.s**2)
    r = magnitude_in(radius, u.m)
    if (
        np.ma.is_masked(degree)
        or not n.size
        or n.ndim != 1
        or n.dtype.kind not in "iu"
        or np.any(n < 0)
        or np.any(n[1:] <= n[:-1])
        or any(
            np.ma.is_masked(x)
            or np.asarray(x).dtype.kind not in "fiu"
            or not np.isfinite(x).all()
            for x in (v, r)
        )
        or np.shape(v)[-1:] != n.shape
        or (np.ndim(r) and np.shape(r) != np.shape(v)[:-1])
        or np.any(np.asarray(r) <= 0)
    ):
        raise ValueError("Invalid degree potentials or radii")
    r = np.asarray(r)[..., None]
    with np.errstate(over="raise", invalid="raise"):
        d = -(n.astype(float) + 1) * (v / r)
        dd = -(n.astype(float) + 2) * (d / r)
    return d * u.m / u.s**2, dd / u.s**2


class _SurfaceRadial(NamedTuple):
    ids: tuple
    radius: u.Quantity
    height: u.Quantity
    disturbance: u.Quantity
    anomaly: u.Quantity
    missing: np.ndarray


def _surface_radial_terms(
    degree,
    potential,
    *,
    sample_ids,
    sample_radius,
    sites,
    surface_ids,
    surface_height,
    missing,
):
    """Evaluate supplied disturbing potentials on a declared height surface.

    All rows must match ordered site IDs. Surface height is a scalar fixed
    ellipsoidal height or one ellipsoidal height per site (e.g. relief).
    Sample radius is the radius at which each degree row was evaluated;
    it must agree with the actual geocentric radius. No continuation or
    normal-field subtraction is performed.
    """
    ids = _ids(sample_ids)
    if (
        not isinstance(sites, FieldSites)
        or ids != sites.ids
        or _ids(surface_ids) != ids
    ):
        raise ValueError("Crossed site labels")
    height = magnitude_in(surface_height, u.m)
    radius = magnitude_in(sample_radius, u.m)
    v = magnitude_in(potential, u.m**2 / u.s**2)
    n = len(ids)
    mask = np.asarray(missing)
    if (
        np.shape(height) not in ((), (n,))
        or np.shape(radius) != (n,)
        or np.shape(v) != (n, np.size(degree))
        or np.ma.is_masked(missing)
        or mask.shape != (n,)
        or mask.dtype != bool
        or any(
            np.ma.is_masked(x) or np.asarray(x).dtype.kind not in "fiu"
            for x in (height, radius, v)
        )
        or not np.isfinite(height).all()
        or not np.isfinite(radius).all()
    ):
        raise ValueError("Invalid surface samples")
    positions = [sites.points[k].position for k in ids]
    actual_r = np.array([p.spherical.radius.nominal.m_as(u.m) for p in positions])
    actual_h = np.array([p.geodetic.height.nominal.m_as(u.m) for p in positions])
    # Compare at a position-scaled floating point round-off tolerance.
    tol = 32 * np.finfo(float).eps * actual_r
    if np.any(abs(actual_r - radius) > tol) or np.any(abs(actual_h - height) > tol):
        raise ValueError("Samples do not match the declared surface")
    active = ~mask
    d, _ = _radial_terms(degree, v[active] * u.m**2 / u.s**2, actual_r[active] * u.m)
    disturbance = np.full(n, np.nan)
    anomaly = disturbance.copy()
    disturbance[active] = [-fsum(row) for row in d.m_as(u.m / u.s**2)]
    # Form the degree-wise anomaly directly: degree one is exactly zero.
    weights = np.asarray(degree, dtype=float) - 1
    anomaly[active] = [
        fsum(row) for row in weights * (v[active] / actual_r[active, None])
    ]
    if (
        not np.isfinite(disturbance[active]).all()
        or not np.isfinite(anomaly[active]).all()
    ):
        raise ValueError("Unrepresentable radial observable")
    return _SurfaceRadial(
        ids,
        actual_r * u.m,
        actual_h * u.m,
        disturbance * u.m / u.s**2,
        anomaly * u.m / u.s**2,
        mask.copy(),
    )
