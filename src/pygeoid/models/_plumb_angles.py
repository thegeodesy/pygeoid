"""Exact signed upward plumb direction in a declared local NED frame."""

from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.fields import FieldSites
from thegeodesy.geometry import LocalFrame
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


class _LabelledPlumb(NamedTuple):
    id: str
    missing: bool
    frame: LocalFrame
    convention: str
    angular_unit: u.Unit
    angles: _PlumbAngles | None


def _labelled_plumb_angles(rows, sites, *, pole_longitudes, convention, angular_unit):
    """Apply signed plumb angles to aligned local-acceleration rows.

    The retained NED frame records the geodetic normal and polar meridian.
    Angles are exact projected angles ('finite') or horizontal/down ratios
    ('linear'). Both describe the upward plumb, not gravity acceleration.
    Masked or non-downward vectors have no angles; the latter are not masked.
    Only radians or arcseconds are accepted. The up vector remains in NED.
    """
    if not isinstance(sites, FieldSites):
        raise TypeError("Expected FieldSites")
    if convention not in ("finite", "linear") or angular_unit not in (
        u.rad,
        u.arcsecond,
    ):
        raise ValueError("Expected explicit angle convention and unit")
    rows = tuple(rows)
    if tuple(row[0] for row in rows) != tuple(sites.ids):
        raise ValueError("Unaligned acceleration rows")
    if set(pole_longitudes) - set(sites.ids):
        raise ValueError("Unknown polar site")
    result = []
    for row in rows:
        # Nominal local rows and total-gravity rows share these five fields.
        key, missing, _, _, total = row[:5]
        if not isinstance(missing, (bool, np.bool_)):
            raise ValueError("Expected a Boolean mask")
        frame = LocalFrame(
            sites.points[key].position,
            axes="NED",
            pole_longitude=pole_longitudes.get(key),
        )
        angles = None
        if not missing:
            raw = magnitude_in(total, u.m / u.s**2)
            v = np.asarray(raw)
            if (
                np.ma.is_masked(raw)
                or v.shape != (3,)
                or v.dtype.kind not in "fiu"
                or not np.isfinite(v).all()
            ):
                raise ValueError("Invalid NED acceleration")
            if v[2] > 0:
                angles = _plumb_angles(total)
                if convention == "linear":
                    n, e, d = v.astype(float)
                    with np.errstate(over="ignore"):
                        values = np.array([-n / d, -e / d, np.hypot(n / d, e / d)])
                    if not np.isfinite(values).all():
                        raise ValueError("Unrepresentable linear angles")
                    angles = _PlumbAngles(
                        angles.up, *(value * u.rad for value in values)
                    )
                with np.errstate(over="ignore"):
                    angles = _PlumbAngles(
                        angles.up, *(value.to(angular_unit) for value in angles[1:])
                    )
                if not all(np.isfinite(value.magnitude) for value in angles[1:]):
                    raise ValueError("Unrepresentable angular output")
        result.append(
            _LabelledPlumb(key, bool(missing), frame, convention, angular_unit, angles)
        )
    return tuple(result)
