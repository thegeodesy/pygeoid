"""Declared surface geometry for labelled geodetic grid nodes."""

from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.fields import FieldSites
from thegeodesy.geometry import Ellipsoid, LocalFrame, Position, Site
from thegeodesy.metrology import Quantity, magnitude_in
from thegeodesy.referencing import Epoch
from thegeodesy.referencing.heights import Height, VerticalReference

from ._gravity import _ids
from ._topographic_samples import _ComputationHeights


class _EvaluationSurface(NamedTuple):
    ids: tuple[str, ...]
    shape: tuple[int, int]
    latitude: u.Quantity
    longitude: u.Quantity
    surface: str
    reference: VerticalReference
    ellipsoid: Ellipsoid
    frame: str
    epoch: Epoch
    mask: tuple[bool, ...]
    sites: FieldSites | None
    local_frames: tuple
    effective_height: ObservationVector
    geocentric_latitude: ObservationVector
    geocentric_longitude: ObservationVector
    geocentric_radius: ObservationVector


def _magnitudes(value, unit, ndim):
    raw = magnitude_in(value, unit)
    a = np.asarray(raw)
    if (
        np.ma.isMaskedArray(raw)
        or a.ndim != ndim
        or not a.size
        or a.dtype.kind not in "fiu"
        or not np.isfinite(a).all()
    ):
        raise ValueError("Expected finite unmasked coordinate magnitudes")
    with np.errstate(over="ignore", invalid="ignore"):
        out = a.astype(float)
    if not np.isfinite(out).all():
        raise ValueError("Unrepresentable coordinate magnitudes")
    return out


def _meridian(longitude):
    """Choose an equivalent principal east longitude, retaining exact axes."""
    if abs(longitude) > np.pi:
        longitude = np.remainder(longitude, 2 * np.pi)
        if longitude > np.pi:
            longitude -= 2 * np.pi
    return longitude * u.rad


def _sphere_height(phi, lam, radius, ellipsoid, frame, epoch, pole):
    """Intersect the outward geodetic normal with the fixed-radius sphere."""
    origin = Position.from_geodetic(
        phi, lam, 0 * u.m, ellipsoid=ellipsoid, frame=frame, epoch=epoch
    )
    normal = -LocalFrame(origin, axes="NED", pole_longitude=pole).matrix[2]
    p = origin.xyz.nominal.m_as(u.m)
    along = p @ normal
    transverse = np.hypot.reduce(p - along * normal)
    if transverse >= radius:
        raise ValueError("Sphere has no regular outward normal intersection")
    # |p+h*n|²=(p.n+h)²+|p-(p.n)n|². Select the outward root, not the
    # far intersection on the other side of the ellipsoid.
    q = transverse / radius
    root = radius * np.sqrt((1 - q) * (1 + q))
    # Rationalise root-along to retain small heights when the sphere
    # radius is near the radius of the original ellipsoidal point. Scale
    # the quotient independently to avoid squaring either radius.
    original_radius = np.hypot.reduce(p)
    scale = max(radius, original_radius)
    h = (radius - original_radius) * (
        (radius / scale + original_radius / scale) / (root / scale + along / scale)
    )
    return Quantity.exact(h * u.m)


def _evaluation_surface(
    latitude,
    longitude,
    *,
    ids,
    ellipsoid,
    reference,
    frame,
    epoch,
    surface,
    mask,
    height=None,
    radius=None,
):
    """Construct paired coordinates and NED axes from a declared surface.

    Parameters
    ----------
    latitude, longitude : pint.Quantity
        One-dimensional ordered geodetic latitude and east longitude axes.
        Coordinates have angular units. Longitudes may include a repeated
        seam; original axes and row-major support are retained.
    ids : sequence of str
        One unique evaluation identity per node in latitude-major order.
    ellipsoid : thegeodesy.geometry.Ellipsoid
        Geometric reference of the supplied geodetic angles, including body.
    reference : thegeodesy.referencing.heights.VerticalReference
        Explicit ellipsoidal vertical datum and known tide convention of
        that geometry. The caller declares compatibility with the ellipsoid
        and frame; no datum conversion is inferred.
    frame, epoch
        Body-fixed frame and explicit scalar coordinate Epoch.
    surface : {'ellipsoid', 'sphere'}
        For 'ellipsoid', supply a final ellipsoidal Height (scalar or
        row-major vector), or the labelled result of the existing height
        resolver. A constant nonzero height is a parallel surface, not an
        ellipsoid with its axes enlarged. For 'sphere', supply a fixed
        positive scalar geocentric radius. Intersect each geodetic normal
        with this sphere on its outward branch, retaining geodetic labels.
        The sphere radius is not the harmonic expansion radius. Its
        effective ellipsoidal height varies with latitude in general.
    mask : array-like of bool
        Explicit missing flags with shape (n_latitude, n_longitude). Any
        height resolver mask is combined with this mask before positioning.
    height, radius : optional
        Exactly the one appropriate to the chosen surface. Height
        offsets or vertical separations must already have been resolved.

    Returns
    -------
    _EvaluationSurface
        Original axes in radians, row-major IDs and mask, geometry metadata,
        effective ellipsoidal heights in metres, paired geocentric angles
        in radians and radii in metres as aligned ObservationVectors.
        The FieldSites contains active IDs only (None if all missing);
        local_frames is aligned with all IDs, with None at a masked node.
        NED uses the ellipsoid normal at either type of surface. At an
        exact pole the declared longitude supplies a meridian for the
        horizontal axes and the otherwise arbitrary geocentric longitude.

    Notes
    -----
    No physical value is synthesised, no masked node is constructed from
    a substituted height, and no frame change or epoch propagation is
    undertaken. Numeric placeholders in masked ObservationVectors are
    not coordinates. Supplied height source responses are retained by
    Position and Quantity. Sphere radii are exact parameters.

    Examples
    --------
    >>> surface = Ellipsoid("sphere", "Earth", 2*u.m, 0)
    >>> ref = VerticalReference("ellipsoidal", "F surface", "zero-tide")
    >>> result = _evaluation_surface(
    ...     [0, 90]*u.deg, [0]*u.deg, ids=("equator", "pole"),
    ...     ellipsoid=surface, reference=ref, frame="F",
    ...     epoch=Epoch(2451545, scale="tt"), surface="sphere",
    ...     radius=3*u.m, mask=[[False], [False]])
    >>> result.geocentric_radius.values.nominal.magnitude.tolist()
    [3.0, 3.0]
    >>> result.effective_height.values.nominal.magnitude.tolist()
    [1.0, 1.0]
    """
    y = _magnitudes(latitude, u.rad, 1)
    x = _magnitudes(longitude, u.rad, 1)
    shape = (len(y), len(x))
    ids = _ids(ids)
    missing = np.asarray(mask)
    if (
        len(ids) != len(y) * len(x)
        or np.any(abs(y) > np.pi / 2)
        or np.ma.isMaskedArray(mask)
        or missing.dtype != bool
        or missing.shape != shape
        or not isinstance(ellipsoid, Ellipsoid)
        or not isinstance(reference, VerticalReference)
        or reference.kind != "ellipsoidal"
        or reference.tide is None
        or not isinstance(frame, str)
        or not frame
        or frame.strip() != frame
        or not isinstance(epoch, Epoch)
        or epoch.shape != ()
    ):
        raise ValueError("Invalid labelled geodetic geometry or reference")
    missing = missing.ravel().copy()
    if surface == "ellipsoid":
        if radius is not None or not isinstance(height, (Height, _ComputationHeights)):
            raise ValueError("Expected final declared ellipsoidal height only")
        if height.reference != reference:
            raise ValueError("Incompatible height datum or tide convention")
        if isinstance(height, _ComputationHeights):
            if height.samples.ids != ids:
                raise ValueError("Misaligned resolved height labels")
            missing |= np.asarray(height.samples.mask)
            values = height.samples.values
        else:
            values = height.values
        values = values.to(u.m)
        if values.nominal.shape == ():
            values = values * np.ones(len(ids))
        if values.nominal.shape != (len(ids),):
            raise ValueError("Expected scalar or row-major effective heights")
    elif surface == "sphere":
        if height is not None or radius is None:
            raise ValueError("Expected a fixed spherical radius only")
        radius = float(_magnitudes(radius, u.m, 0))
        if radius <= 0:
            raise ValueError("Expected positive spherical radius")
    else:
        raise ValueError("Unknown evaluation surface")

    stored, frames, points = [], [], {}
    for k, key in enumerate(ids):
        if missing[k]:
            stored.append(
                tuple(Quantity.exact(0 * unit) for unit in (u.m, u.rad, u.rad, u.m))
            )
            frames.append(None)
            continue
        i, j = divmod(k, len(x))
        phi, lam = y[i] * u.rad, _meridian(x[j])
        pole = lam if abs(y[i]) == np.pi / 2 else None
        h = (
            values[k]
            if surface == "ellipsoid"
            else _sphere_height(phi, lam, radius, ellipsoid, frame, epoch, pole)
        )
        position = Position.from_geodetic(
            phi, lam, h, ellipsoid=ellipsoid, frame=frame, epoch=epoch
        )
        spherical = position.spherical
        local = LocalFrame(position, axes="NED", pole_longitude=pole)
        points[key] = Site(key, position)
        frames.append(local)
        lon = spherical.longitude if pole is None else Quantity.exact(pole)
        stored.append((h, spherical.latitude, lon, spherical.radius))
    flags = tuple(map(bool, missing))
    rows = tuple(
        ObservationVector(ids, Quantity.stack(column), flags)
        for column in zip(*stored, strict=True)
    )
    return _EvaluationSurface(
        ids,
        shape,
        y * u.rad,
        x * u.rad,
        surface,
        reference,
        ellipsoid,
        frame,
        epoch,
        flags,
        FieldSites(points) if points else None,
        tuple(frames),
        *rows,
    )
