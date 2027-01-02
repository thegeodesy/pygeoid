"""Astronomical coordinates of a physical upward plumb direction."""

from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.geometry import LocalFrame


class AstronomicalDeflection(NamedTuple):
    """Nominal angles and derivatives with respect to the supplied direction."""

    latitude: u.Quantity
    longitude: u.Quantity | None
    latitude_offset: u.Quantity
    longitude_offset: u.Quantity | None
    latitude_jacobian: np.ndarray | None
    longitude_jacobian: np.ndarray | None
    longitude_offset_jacobian: np.ndarray | None


def astronomical_deflection(up, *, frame, axes):
    """Resolve astronomical coordinates in a declared body-fixed frame.

    Parameters
    ----------
    up : array-like of float
        Physical upward plumb direction, not downward acceleration.
        Dimensionless three-vector; its norm need not be one.
    frame : thegeodesy.geometry.LocalFrame
        Local frame at the reference geodetic site, including the explicit
        meridian at a pole.
    axes : {'cartesian', 'local'}
        Components in the frame's body-fixed Cartesian axes or its local
        ENU/NED order, respectively.

    Returns
    -------
    AstronomicalDeflection
        Latitude and east longitude in radians, and astronomical minus
        geodetic offsets. Longitude offsets wrap to [-pi, pi). Longitude
        is undefined on the Cartesian axis; a geodetic pole has no
        longitude offset even when a local meridian is supplied. Jacobians
        are radians per input component at fixed frame, not coordinate or
        calibration responses. Undefined derivatives are None at the axis
        and the longitude branch cut (separately for the wrapped offset).

    Notes
    -----
    These are coordinate differences, not finite projected local angles
    or the first-order east deflection multiplied by a secant.

    Examples
    --------
    >>> from thegeodesy.geometry import Ellipsoid, Position
    >>> from thegeodesy.referencing import Epoch
    >>> earth = Ellipsoid("sphere", "Earth", 6371 * u.km, 0)
    >>> origin = Position([6371, 0, 0] * u.km, earth, "F", Epoch(2451545, scale="tt"))
    >>> result = astronomical_deflection(
    ...     [1, 1, 0], frame=LocalFrame(origin), axes="cartesian"
    ... )
    >>> round(float(result.longitude_offset.m_as(u.deg)), 10)
    45.0
    """
    if not isinstance(frame, LocalFrame) or axes not in ("cartesian", "local"):
        raise ValueError("Require a declared local frame and component axes")
    if np.ma.isMaskedArray(up) or hasattr(up, "units") or hasattr(up, "nominal"):
        raise ValueError("Require an explicit dimensionless nominal direction")
    v = np.asarray(up)
    if v.shape != (3,) or v.dtype.kind not in "fiu" or not np.isfinite(v).all():
        raise ValueError("Invalid plumb direction")
    with np.errstate(over="ignore"):
        v = v.astype(float)
    if not np.isfinite(v).all():
        raise ValueError("Unrepresentable plumb direction")
    scale = np.max(np.abs(v))
    if scale == 0:
        raise ValueError("Undefined zero plumb direction")
    rotation = frame.matrix.T if axes == "local" else np.eye(3)
    x, y, z = rotation @ (v / scale)
    rho = np.hypot(x, y)
    latitude = np.arctan2(z, rho)
    phi, lam, _ = frame.origin.geodetic
    delta_phi = latitude - float(phi.nominal.m_as(u.rad))
    longitude = delta_lam = jlat = jlon = joffset = None
    # Scale Cartesian horizontal components independently so that a
    # dominant vertical component cannot erase a resolved longitude.
    horizontal_scale = scale
    if axes == "cartesian":
        horizontal_scale = max(abs(v[0]), abs(v[1]))
        if horizontal_scale:
            x, y = v[:2] / horizontal_scale
    horizontal = np.hypot(x, y)
    if horizontal != 0:
        longitude = np.arctan2(y, x)
        norm2 = rho * rho + z * z
        jlat = np.array([-z * (x / horizontal), -z * (y / horizontal), rho]) / norm2
        with np.errstate(over="ignore", invalid="ignore"):
            jlon = np.array([-y / horizontal, x / horizontal, 0.0]) / horizontal
            jlat = (jlat @ rotation) / scale
            candidate = (jlon @ rotation) / horizontal_scale
        if not np.isfinite(jlat).all():
            jlat = None
        if np.isfinite(candidate).all() and not (y == 0 and x < 0):
            jlon = candidate
        else:
            jlon = None
        if frame.pole_longitude is None:
            difference = longitude - float(lam.nominal.m_as(u.rad))
            delta_lam = difference
            if difference >= np.pi:
                delta_lam -= 2 * np.pi
            elif difference < -np.pi:
                delta_lam += 2 * np.pi
            if abs(delta_lam) != np.pi and np.isfinite(candidate).all():
                joffset = candidate
    return AstronomicalDeflection(
        latitude * u.rad,
        None if longitude is None else longitude * u.rad,
        delta_phi * u.rad,
        None if delta_lam is None else delta_lam * u.rad,
        jlat,
        jlon,
        joffset,
    )
