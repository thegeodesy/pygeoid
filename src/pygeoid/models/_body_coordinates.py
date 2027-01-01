"""Explicit body-fixed coordinate interpretation for supplied models."""

import numpy as np
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid, Position
from thegeodesy.metrology import magnitude_in


def _body_coordinates(
    model,
    *,
    ids,
    latitude,
    longitude,
    vertical,
    latitude_kind,
    longitude_direction,
    ellipsoid,
    frame,
    epoch,
    spin,
):
    """Return labelled Cartesian positions and signed rotation rate."""
    if (
        not isinstance(ellipsoid, Ellipsoid)
        or model.body != ellipsoid.body
        or frame is None
        or model.frame != frame
        or longitude_direction not in ("east", "west")
        or latitude_kind not in ("geodetic", "planetocentric")
    ):
        raise ValueError("Incompatible or missing physical convention")
    rate = magnitude_in(spin, u.rad / u.s)
    if (
        np.ndim(rate)
        or np.ma.is_masked(rate)
        or np.asarray(rate).dtype.kind not in "iuf"
        or not np.isfinite(rate)
    ):
        raise ValueError("Expected a signed finite scalar rotation")
    if isinstance(ids, (str, bytes, set, frozenset, dict)) or np.ma.is_masked(ids):
        raise ValueError("Expected ordered point IDs")
    ids = tuple(ids)
    if len(set(ids)) != len(ids) or any(
        q.shape != (len(ids),) for q in (latitude, longitude, vertical)
    ):
        raise ValueError("Invalid labelled coordinates")
    if np.asarray(longitude.magnitude).dtype.kind not in "fiu":
        raise ValueError("Expected real longitudes")
    lon = longitude if longitude_direction == "east" else -longitude.astype(float)
    constructor = (
        Position.from_geodetic
        if latitude_kind == "geodetic"
        else Position.from_spherical
    )
    points = tuple(
        constructor(a, b, c, ellipsoid=ellipsoid, frame=frame, epoch=epoch)
        for a, b, c in zip(latitude, lon, vertical, strict=True)
    )
    return ids, points, spin, abs(float(rate)) * u.rad / u.s
