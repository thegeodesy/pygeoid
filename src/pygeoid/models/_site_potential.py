"""Scalar observables derived from the existing site evaluation."""

import numpy as np
from scipy.sparse import diags
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.gravity import LevelEllipsoid, centrifugal, normal_gravity
from thegeodesy.metrology import Quantity, propagate

from ._reference_settings import GravityReference

_POTENTIAL = u.m**2 / u.s**2
_ACCELERATION = u.m / u.s**2


def _gravity_potential(result):
    """Add the centrifugal potential once, using the recorded spin."""
    v = result.gravitational_potential.values
    if result.omega is not None:
        spin = centrifugal(result.sites, result.omega, body=result.model.body)
        v = v + spin.samples.rows.values
    return ObservationVector(result.ids, v.to(_POTENTIAL), result.mask)


def _norm(vector):
    """Take the norm after composition, retaining shared signed responses."""
    q = tuple(c.values.to(_ACCELERATION) for c in vector.components)
    x = np.stack([c.nominal.magnitude for c in q])
    length = np.hypot.reduce(x, axis=0)
    # The norm at an exact zero is zero; there is no regular first-order
    # uncertainty propagation at an uncertain zero.
    for i in np.flatnonzero(length == 0):
        if any(c[i].responses for c in q):
            raise ValueError("Uncertain zero acceleration has no norm derivative")
    derivative = np.divide(x, length, out=np.zeros_like(x), where=length != 0)
    magnitude = propagate(
        length * _ACCELERATION,
        *((c, diags(d, format="csr")) for c, d in zip(q, derivative, strict=True)),
    )
    return ObservationVector(vector.sites.ids, magnitude, vector.components[0].mask)


def _coordinates(result, at_zero):
    """Return labelled geodetic latitude and effective ellipsoidal height."""
    if type(at_zero) is not bool:
        raise ValueError("Specify whether to use the reference surface")
    geodetic = [result.sites.points[k].position.geodetic for k in result.ids]
    lat = Quantity.stack(p.latitude for p in geodetic)
    h = (
        Quantity.exact(np.zeros(len(result.ids)) * u.m)
        if at_zero
        else Quantity.stack(p.height for p in geodetic)
    )
    return lat, h


def _normal_gravity(result, reference, at_zero):
    """Evaluate the closed normal field with an explicit compatible surface."""
    if isinstance(reference, GravityReference):
        if reference.tide_system != result.model.tide_system or any(
            epoch != reference.epoch for epoch in result.sites.epochs
        ):
            raise ValueError("Incompatible normal-reference epoch or tide convention")
        reference = reference.field
    if not isinstance(reference, LevelEllipsoid):
        raise TypeError("Supply an explicit normal LevelEllipsoid or GravityReference")
    if any(
        p.position.ellipsoid != reference.surface for p in result.sites.points.values()
    ):
        raise ValueError("Require the normal-reference ellipsoid at every site")
    lat, h = _coordinates(result, at_zero)
    value = normal_gravity(
        lat, ellipsoidal_height=h, field=reference, law="closed", unit=_ACCELERATION
    )
    return ObservationVector(result.ids, value, result.mask)
