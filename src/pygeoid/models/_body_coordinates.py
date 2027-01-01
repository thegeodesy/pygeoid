"""Explicit body-fixed coordinate interpretation for supplied models."""

import numpy as np
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid, Position
from thegeodesy.metrology import magnitude_in
from thegeodesy.referencing import Epoch

from ._model import GravityModel


def _coordinate_magnitudes(value, unit, shape):
    if not isinstance(value, u.Quantity):
        raise TypeError("Explicit coordinate units required")
    raw = value.magnitude
    if (
        np.ma.is_masked(raw)
        or np.asarray(raw).dtype.kind not in "fiu"
        or np.shape(raw) != shape
    ):
        raise ValueError("Invalid labelled coordinate magnitudes")
    converted = magnitude_in(value, unit)
    if not np.isfinite(converted).all():
        raise ValueError("Nonfinite coordinate magnitudes")
    return np.asarray(converted, dtype=float)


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
    """Return labelled Cartesian positions and signed rotation rate.

    The model and geometric ellipsoid must declare the same body, with
    coordinates supplied in the model's frame at an explicit scalar epoch.
    Geodetic vertical means signed ellipsoidal height; planetocentric
    vertical means positive centre distance. The model expansion radius
    is independent of the ellipsoid's semi-major axis. Positive-east
    longitude is used internally, regardless of the signed spin about +Z.
    A negative spin denotes retrograde rotation for the supplied axes;
    it is not a request to reverse a caller's longitude convention.
    No frame transformation, epoch propagation or rotation field is added.
    """
    if (
        not isinstance(model, GravityModel)
        or not isinstance(ellipsoid, Ellipsoid)
        or model.body != ellipsoid.body
        or not isinstance(frame, str)
        or not frame.strip()
        or model.frame != frame
        or not isinstance(epoch, Epoch)
        or epoch.shape != ()
        or longitude_direction not in ("east", "west")
        or latitude_kind not in ("geodetic", "planetocentric")
    ):
        raise ValueError("Incompatible or missing physical convention")
    # Multiplying by one second allows the public angle conversion to
    # distinguish a genuine rotation rate from an unlabelled inverse time.
    if not isinstance(spin, u.Quantity):
        raise TypeError("Explicit angular rotation rate required")
    rate = _coordinate_magnitudes(spin * u.s, u.rad, ())
    if isinstance(ids, (str, bytes, set, frozenset, dict)) or np.ma.is_masked(ids):
        raise ValueError("Expected ordered point IDs")
    ids = tuple(ids)
    if (
        not ids
        or any(not isinstance(key, str) or not key or key.strip() != key for key in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("Invalid labelled coordinates")
    shape = (len(ids),)
    lat = _coordinate_magnitudes(latitude, u.rad, shape)
    lon = _coordinate_magnitudes(longitude, u.rad, shape)
    height = _coordinate_magnitudes(vertical, u.m, shape)
    if longitude_direction == "west":
        lon = -lon
    constructor = (
        Position.from_geodetic
        if latitude_kind == "geodetic"
        else Position.from_spherical
    )
    points = tuple(
        constructor(
            a * u.rad, b * u.rad, c * u.m, ellipsoid=ellipsoid, frame=frame, epoch=epoch
        )
        for a, b, c in zip(lat, lon, height, strict=True)
    )
    return ids, points, spin, abs(float(rate)) * u.rad / u.s
