"""Exact signed upward plumb direction in a declared local NED frame."""

from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in


class _PlumbAngles(NamedTuple):
    up: np.ndarray
    north: u.Quantity
    east: u.Quantity
    total: u.Quantity


def _plumb_angles(gravity_ned):
    """Resolve minus acceleration in a supplied geodetic NED basis.

    Components are projected angles atan2(up_N, up_U), atan2(up_E, up_U).
    A polar basis must already have an explicit meridian.
    """
    raw = magnitude_in(gravity_ned, u.m / u.s**2)
    v = np.asarray(raw)
    if (
        np.ma.is_masked(raw)
        or v.dtype.kind not in "fiu"
        or v.shape[-1:] != (3,)
        or not np.isfinite(v).all()
    ):
        raise ValueError("Invalid NED acceleration")
    v = v.astype(float, copy=False)
    if not v.size or np.any(v[..., 2] <= 0):
        raise ValueError("Require a downward gravity vector")
    scaled = -v / np.max(np.abs(v), axis=-1, keepdims=True)
    n, e, down = np.moveaxis(scaled, -1, 0)
    up = -down
    return _PlumbAngles(
        scaled / np.linalg.norm(scaled, axis=-1, keepdims=True),
        np.arctan2(n, up) * u.rad,
        np.arctan2(e, up) * u.rad,
        np.arctan2(np.hypot(n, e), up) * u.rad,
    )
