"""Finite relative plumb angles on the evaluation's geodetic NED axes."""

from typing import NamedTuple

import numpy as np
from thegeodesy import gravity, u
from thegeodesy.fields import VectorSamples
from thegeodesy.geometry import LocalFrame
from thegeodesy.metrology import Quantity, propagate

from ._plumb_angles import _labelled_plumb_angles, _PlumbAngles

_ACC = u.m / u.s**2


class _Angle(NamedTuple):
    nominal: u.Quantity
    measured: Quantity | None


class _SiteDeflection(NamedTuple):
    id: str
    missing: bool
    frame: LocalFrame
    angle: _Angle | None
    north: _Angle | None
    east: _Angle | None
    linear: _PlumbAngles | None


def _measured_angle(value, g, normal, derivative, angular_unit):
    if not np.isfinite(value.magnitude):
        return None
    if derivative is None:
        # The nominal angle can exist without a unique differential.
        measured = None if g.responses or normal.responses else Quantity.exact(value)
    else:
        a, b = derivative
        measured = propagate(value, (g, a[None, :]), (normal, b[None, :]))
    return _Angle(
        value.to(angular_unit),
        None if measured is None else measured.to(angular_unit),
    )


def _direction(v):
    scale = np.max(np.abs(v))
    if scale == 0:
        return None
    q = v / scale
    norm = np.hypot.reduce(q)
    return q / norm, norm, scale


def _total_derivative(g, n):
    gu, gn, gs = g
    nu, nn, ns = n
    axis = np.cross(gu, nu)
    length = np.hypot.reduce(axis)
    if not length:
        return None
    axis /= length
    return -np.cross(axis, gu) / gn / gs, np.cross(axis, nu) / nn / ns


def _projected_derivative(v, axis):
    h, d = v[axis], v[2]
    scale = max(abs(h), abs(d))
    if not scale:
        return None
    h, d = h / scale, d / scale
    derivative = np.zeros(3)
    derivative[axis], derivative[2] = -d, h
    return derivative / (h * h + d * d) / scale


def _finite(g, normal, angular_unit):
    a, b = g.nominal.magnitude, normal.nominal.magnitude
    ga, na = _direction(a), _direction(b)
    if ga is None or na is None:
        return None, None, None
    # A common proper rotation maps NED to (outward, east, north) Cartesian
    # coordinates at the canonical equator/meridian. The released comparison
    # then projects on the *geodetic* normal planes of the original site,
    # not on its geocentric radial planes. No coordinate height is changed.
    values = gravity.finite_deflection(
        np.array([-a[2], a[1], a[0]]) * _ACC,
        np.array([-b[2], b[1], b[0]]) * _ACC,
        0 * u.rad,
        0 * u.rad,
    )
    derivatives = [_total_derivative(ga, na)]
    for axis, angle in enumerate((values.north, values.east)):
        if abs(angle.m_as(u.rad)) == np.pi:
            # Opposite projections lie on the signed angle's branch cut.
            derivatives.append(None)
            continue
        x, y = _projected_derivative(a, axis), _projected_derivative(b, axis)
        derivatives.append(None if x is None or y is None else (x, -y))
    return tuple(
        _measured_angle(value, g, normal, derivative, angular_unit)
        for value, derivative in zip(values, derivatives, strict=True)
    )


def _site_deflection(result, normal_acceleration, angular_unit):
    """Compare actual and independently supplied normal acceleration."""
    if not hasattr(gravity, "finite_deflection"):
        raise NotImplementedError("Finite deflections require thegeodesy 0.0.22")
    if angular_unit not in (u.rad, u.arcsecond):
        raise ValueError("Expected radians or arcseconds")
    if (
        not isinstance(normal_acceleration, VectorSamples)
        or normal_acceleration.sites is not result.sites
        or result.sites.frame in ("NED", "ENU")
        or normal_acceleration.frame != result.sites.frame
        or result.total_acceleration.sites is not result.sites
        or result.total_acceleration.frame != "NED"
        or normal_acceleration.components[0].mask != result.mask
        or result.total_acceleration.components[0].mask != result.mask
    ):
        raise ValueError("Require matching sites, masks and body-fixed normal axes")
    if any(
        c.values.nominal.to_base_units().units != _ACC
        for vector in (result.total_acceleration, normal_acceleration)
        for c in vector.components
    ):
        raise ValueError("Require physical acceleration components")
    actual = tuple(c.values.to(_ACC) for c in result.total_acceleration.components)
    normal = tuple(c.values.to(_ACC) for c in normal_acceleration.components)
    g = tuple(Quantity.stack(q[i] for q in actual) for i in range(len(result.ids)))
    rows = tuple(
        (key, missing, None, None, a.nominal)
        for key, missing, a in zip(result.ids, result.mask, g, strict=True)
    )
    linear = _labelled_plumb_angles(
        rows,
        result.sites,
        pole_longitudes=result.pole_longitudes,
        convention="linear",
        angular_unit=angular_unit,
    )
    out = []
    for i, legacy in enumerate(linear):
        angles = (None, None, None)
        if not legacy.missing:
            ref = legacy.frame.rotate(Quantity.stack(q[i] for q in normal))
            angles = _finite(g[i], ref, angular_unit)
        out.append(
            _SiteDeflection(
                legacy.id, legacy.missing, legacy.frame, *angles, legacy.angles
            )
        )
    return tuple(out)
