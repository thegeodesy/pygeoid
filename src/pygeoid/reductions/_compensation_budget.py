"""Diagnostic mass budget of explicitly supplied spherical thin shells."""

from math import frexp, fsum
from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models._model import _label

from ._compensation_comparison import _angular_mass
from ._compensation_layers import _exterior_shell_potentials, _scalar

_DENSITY = u.kg / u.m**3
_SURFACE_MASS = u.kg / u.m**2
_G = u.m**3 / (u.kg * u.s**2)
_ACCELERATION = u.m / u.s**2


class _BudgetLayer(NamedTuple):
    identity: str
    radius: u.Quantity
    density_contrast: u.Quantity
    thickness: Harmonics
    thickness_unit: u.Unit
    degree_zero_present: bool


class _BudgetEntry(NamedTuple):
    layer: _BudgetLayer
    mass: u.Quantity | None
    attraction: Harmonics


class _CompensationBudget(NamedTuple):
    body: str
    frame: str
    epoch: str
    evaluation_radius: u.Quantity
    gravitational_constant: u.Quantity
    topography: tuple[_BudgetEntry, ...]
    compensation: tuple[_BudgetEntry, ...]
    supplied_mass_residual: u.Quantity | None
    mass_tolerance: u.Quantity
    complete_support: bool
    balanced: bool | None
    total_attraction: Harmonics | None


def _compensation_budget(
    topography,
    compensation,
    *,
    evaluation_radius,
    G,
    body,
    frame,
    epoch,
    complete_support,
    mass_tolerance,
):
    """Account for signed mass and exterior attraction separately.

    Supply nonempty sequences of _BudgetLayer. Thickness coefficients
    describe signed radial displacement in the declared length unit,
    fully normalized real phase-free harmonics in geocentric latitude
    and east longitude, including degree zero. Density contrast is a
    constant signed kg/m³-equivalent quantity (not a density field);
    topographic density contrast must be positive. Compensation radii
    must be strictly below every topographic radius. All IDs are unique.

    evaluation_radius is a common positive geocentric radius, at or
    exterior to every shell, NOT ellipsoidal or orthometric height.
    G has units m³/(kg s²); body, body-fixed frame and epoch are explicit
    shared caller declarations (use "static" for epoch-independent input).
    No conversion of axes, temporal coefficients, or height datum is made.

    Supply complete_support=True only for a complete set of layers and
    coefficient coverage through the declared degree band. Declare
    degree_zero_present=False if C00 is unavailable; its array position
    must then contain a zero placeholder, not an assumed zero mass.
    Differing degree bands or missing C00 also make support incomplete.
    Partial attraction coefficients represent supplied terms only;
    aggregate attraction and a balance verdict are unavailable if
    support is incomplete. The supplied mass residual (kg) is available
    only when every supplied C00 is known; it may be partial even then.

    A shell's mass is 4*pi*a²*density_contrast*thickness_C00.
    Balance is abs(signed mass residual) <= mass_tolerance (kg), not a
    test of attraction cancellation. Attraction harmonics are inward
    positive m/s² at evaluation_radius r; each degree n scales as
    4*pi*G*a²/r² * (n+1)/(2*n+1) * (a/r)**n times surface mass.
    This is a thin-shell, exterior, constant-contrast approximation,
    with exact supplied parameters and no uncertainty propagation.
    No omitted mass, upward/downward datum correction, or finite shell
    thickness effect is inferred.

    >>> h = Harmonics([1], [0])
    >>> top = _BudgetLayer("t", 2*u.m, 1*_DENSITY, h, u.m, True)
    >>> comp = _BudgetLayer("c", 1*u.m, -4*_DENSITY, h, u.m, True)
    >>> budget = _compensation_budget(
    ...     [top], [comp], evaluation_radius=3*u.m, G=1*_G,
    ...     body="Earth", frame="F", epoch="static",
    ...     complete_support=True, mass_tolerance=1e-12*u.kg)
    >>> budget.balanced
    True
    """
    for label in (body, frame, epoch):
        _label(label)
    if type(complete_support) is not bool:
        raise ValueError("Declare complete support explicitly")
    r, g, tol = (
        _scalar(value, unit)
        for value, unit in ((evaluation_radius, u.m), (G, _G), (mass_tolerance, u.kg))
    )
    if min(r, g) <= 0 or tol < 0:
        raise ValueError("Invalid exterior radius, G or mass tolerance")
    top, comp = tuple(topography), tuple(compensation)
    if not top or not comp:
        raise ValueError("Supply topography and compensation")
    seen = set()

    def entry(layer, *, is_top):
        if not isinstance(layer, _BudgetLayer):
            raise TypeError("Expected a declared budget layer")
        _label(layer.identity)
        a = _scalar(layer.radius, u.m)
        rho = _scalar(layer.density_contrast, _DENSITY)
        if (
            layer.identity in seen
            or not 0 < a <= r
            or rho == 0
            or (is_top and rho < 0)
            or not isinstance(layer.thickness, Harmonics)
            or not isinstance(layer.thickness_unit, u.Unit)
            or type(layer.degree_zero_present) is not bool
        ):
            raise ValueError("Invalid layer identity, radius, contrast or support")
        seen.add(layer.identity)
        h = layer.thickness
        if not layer.degree_zero_present and h.cosine[0] != 0:
            raise ValueError("Unavailable C00 must have a zero placeholder")
        length = _scalar(1 * layer.thickness_unit, u.m)
        m, e = frexp(rho)
        lm, le = frexp(length)

        def surface(values):
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite thickness coefficient")
            mantissa, exponent = np.frexp(values)
            with np.errstate(over="raise", invalid="raise", under="ignore"):
                out = np.ldexp(mantissa * m * lm, exponent + e + le)
            if np.any((values != 0) & (out == 0)):
                raise ValueError("Unrepresentable surface mass")
            return out

        mass = Harmonics(surface(h.cosine), surface(h.sine))
        p = _exterior_shell_potentials(
            [(layer.identity, layer.radius, mass, _SURFACE_MASS)],
            evaluation_radius=evaluation_radius,
            G=G,
        )[0][-1]
        integrated = None
        if layer.degree_zero_present:
            # Only C00 contributes to total mass; do not scale other orders.
            mean = Harmonics([mass.cosine[0]], [0])
            integrated = (
                4 * np.pi * _angular_mass(layer.radius, mean, _SURFACE_MASS).cosine[0]
            )
            if not np.isfinite(integrated):
                raise ValueError("Unrepresentable shell mass")
            integrated *= u.kg
        n = np.arange(p.degree + 1)
        weights = np.repeat((n + 1) / r, n + 1)
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            c, s = p.cosine * weights, p.sine * weights
        if (
            not np.isfinite(c).all()
            or not np.isfinite(s).all()
            or np.any((p.cosine != 0) & (c == 0))
            or np.any((p.sine != 0) & (s == 0))
        ):
            raise ValueError("Unrepresentable attraction coefficient")
        return _BudgetEntry(layer, integrated, Harmonics(c, s))

    top_entries = tuple(entry(layer, is_top=True) for layer in top)
    comp_entries = tuple(entry(layer, is_top=False) for layer in comp)
    if max(_scalar(x.radius, u.m) for x in comp) >= min(
        _scalar(x.radius, u.m) for x in top
    ):
        raise ValueError("Compensation must be below topography")
    entries = top_entries + comp_entries
    known = all(x.mass is not None for x in entries)
    residual = fsum(x.mass.m_as(u.kg) for x in entries) * u.kg if known else None
    complete = (
        complete_support and known and len({x.attraction.degree for x in entries}) == 1
    )
    result = None
    balanced = None
    if complete:

        def combine(name):
            rows = (getattr(x.attraction, name) for x in entries)
            return [fsum(terms) for terms in zip(*rows, strict=True)]

        result = Harmonics(combine("cosine"), combine("sine"))
        balanced = bool(abs(residual.m_as(u.kg)) <= tol)
    return _CompensationBudget(
        body,
        frame,
        epoch,
        r * u.m,
        g * _G,
        top_entries,
        comp_entries,
        residual,
        tol * u.kg,
        complete,
        balanced,
        result,
    )
