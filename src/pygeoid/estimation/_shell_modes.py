"""Signed exterior attraction responses for concentric density layers."""

from collections.abc import Mapping
from fractions import Fraction
from math import pi
from types import MappingProxyType
from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.gravity import mass_correction

from ._slab_responses import _real


class _ShellModes(NamedTuple):
    attraction: u.Quantity
    responses: Mapping[str, u.Quantity]
    mass: u.Quantity
    mass_responses: Mapping[str, u.Quantity]


def _mass_coefficients(radii, density):
    """Return volume and moving-face weights with the common 4 pi omitted."""
    # Keep the small radial system exact until the signed sum is formed.
    # Adjacent radii may differ by just one representable step. A fixed
    # outer face must also contribute exactly zero for a small inner shift.
    r = tuple(map(Fraction, radii))
    rho = (0, *map(Fraction, density), 0)
    volumes = tuple((b**3 - a**3) / 3 for a, b in zip(r[:-1], r[1:], strict=True))
    faces = tuple((a - b) * x**2 for a, b, x in zip(rho[:-1], rho[1:], r, strict=True))
    return volumes, faces


def _mass(*pairs):
    """Apply layer or face weights and restore the solid-angle factor."""
    total = sum(
        weight * Fraction(v)
        for weights, values in pairs
        for weight, v in zip(weights, values, strict=True)
        if weight and v
    )
    result = float(Fraction(4 * pi) * total)
    if total and not result:
        raise ValueError("Unrepresentable shell mass")
    return result


def _shell_modes(
    radii,
    density,
    *,
    evaluation_radius,
    gravitational_constant,
    modes,
):
    """Return inward exterior attraction and signed shared source responses.

    radii is one strictly increasing vector of common spherical faces in
    metres, starting at a non-negative radius; density is a vector of
    uniform signed layer densities or contrasts in kg/m³ between faces.
    Evaluation radii are scalar or a one-dimensional vector on or outside
    the entire stack. Supply a positive scalar G in m³/(kg s²).

    modes maps each source ID to (density direction, face-radius direction,
    evaluation-radius direction), with matching shapes and SI-compatible
    units. The last direction is also allowed to be an exact scalar shared
    by all observation radii. Supply explicit zeros for absent effects.
    Return inward acceleration (m/s²) and mass (kg) with signed responses
    in the same units per source amplitude. No covariance is inferred.

    The material layers fill consecutive radial intervals; internal faces
    enter with the density on their inner side minus that on their outer
    side. The radial weights are (b³ − a³)/3 for a density change
    in a layer [a, b] and r² times the density jump for motion of
    a face at r. Both share the solid angle 4π. At the centre a
    face must remain fixed. At an outer-face
    evaluation the source direction must preserve that common boundary
    (otherwise the physical inward attraction derivative is one-sided).
    No interior, nonspherical, finite-cap, rotation or normal-field
    correction is inferred.
    """
    r = _real(radii, u.m)
    rho = _real(density, u.kg / u.m**3)
    target = _real(evaluation_radius, u.m)
    g = _real(gravitational_constant, u.m**3 / u.kg / u.s**2)
    if (
        r.ndim != 1
        or r.size < 2
        or rho.shape != (r.size - 1,)
        or target.ndim > 1
        or not target.size
        or g.ndim
        or any(not np.isfinite(x).all() for x in (r, rho, target, g))
        or r[0] < 0
        or np.any(r[1:] <= r[:-1])
        or np.any(target < r[-1])
        or g <= 0
        or not isinstance(modes, Mapping)
        or not modes
        or any(not isinstance(k, str) or not k.strip() for k in modes)
    ):
        raise ValueError("Invalid spherical layer support or sources")
    unit = u.m / u.s**2
    gq = float(g) * u.m**3 / u.kg / u.s**2
    rq = target * u.m

    def attraction(mass):
        return mass_correction(
            mass * u.kg, evaluation_radius=rq, gravitational_constant=gq
        ).m_as(unit)

    volumes, faces = _mass_coefficients(r, rho)
    mass = _mass((volumes, rho))
    nominal = attraction(mass)
    responses = {}
    mass_responses = {}
    for key, direction in modes.items():
        if not isinstance(direction, (tuple, list)) or len(direction) != 3:
            raise ValueError("Supply all three signed shell directions")
        drho, dr, dt = (
            _real(value, units)
            for value, units in zip(direction, (u.kg / u.m**3, u.m, u.m), strict=True)
        )
        if (
            drho.shape != rho.shape
            or dr.shape != r.shape
            or dt.shape not in ((), target.shape)
            or any(not np.isfinite(x).all() for x in (drho, dr, dt))
            or (r[0] == 0 and dr[0] != 0)
            or np.any((target == r[-1]) & (dt != dr[-1]))
        ):
            raise ValueError("Invalid or non-tangent shell direction")
        dm = _mass((volumes, drho), (faces, dr))
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            change = attraction(dm) - 2 * nominal * (dt / target)
        if not np.isfinite(change).all():
            raise ValueError("Unrepresentable shell response")
        responses[key] = change * unit
        mass_responses[key] = dm * u.kg
    return _ShellModes(
        nominal * unit,
        MappingProxyType(responses),
        mass * u.kg,
        MappingProxyType(mass_responses),
    )
