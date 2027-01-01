"""Compare two explicitly balanced spherical compensation choices."""

from collections.abc import Mapping
from math import frexp, fsum
from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.metrology import Quantity, magnitude_in
from thegeodesy.numerics import Harmonics, synthesis

from pygeoid.models._model import _label

from ._compensation_layers import _exterior_shell_potentials, _scalar

_ACCELERATION = u.m / u.s**2
_MASS_PER_AREA = u.kg / u.m**2
_G = u.m**3 / u.kg / u.s**2


class _ShellCorrection(NamedTuple):
    identity: str
    radius: u.Quantity
    surface_mass: Harmonics
    surface_mass_unit: u.Unit
    angular_mass: Harmonics
    mass: u.Quantity
    potential: Harmonics
    attraction: ObservationVector


class _CompensationChoice(NamedTuple):
    identity: str
    layers: tuple[_ShellCorrection, ...]
    angular_mass_residual: Harmonics
    mass_residual: u.Quantity
    compensation_attraction: ObservationVector
    total_attraction: ObservationVector
    anomaly: ObservationVector


class _CompensationComparison(NamedTuple):
    body: str
    frame: str
    radius: u.Quantity
    gravitational_constant: u.Quantity
    latitude: u.Quantity
    longitude: u.Quantity
    balance: str
    observed: ObservationVector
    topography: tuple[_ShellCorrection, ...]
    topographic_attraction: ObservationVector
    bouguer: ObservationVector
    left: _CompensationChoice
    right: _CompensationChoice
    right_minus_left: ObservationVector


def _angular_mass(radius, coefficients, unit):
    """Return surface mass times radius squared, preserving all orders."""
    a, ae = frexp(_scalar(radius, u.m))
    z, ze = frexp(_scalar(1 * unit, _MASS_PER_AREA))

    def scaled(c):
        x, e = np.frexp(c)
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            out = np.ldexp(x * a * a * z, e + 2 * ae + ze)
        if np.any((c != 0) & (out == 0)):
            raise ValueError("Unrepresentable angular mass")
        return out

    return Harmonics(scaled(coefficients.cosine), scaled(coefficients.sine))


def _balance(layers, policy):
    """Check complete signed mass balance at the declared angular support."""

    def combine(name):
        values = [getattr(layer.angular_mass, name) for layer in layers]
        out = np.empty_like(values[0])
        for i, terms in enumerate(zip(*values, strict=True)):
            out[i] = fsum(terms)
            if policy == "column" or name == "cosine" and i == 0:
                # Input mass scaling has a few binary64 rounding steps;
                # fsum maintains small residuals after signed cancellation.
                bound = 32 * np.finfo(float).eps * fsum(map(abs, terms))
                if abs(out[i]) > bound:
                    raise ValueError("Compensation violates declared mass balance")
        return out

    return Harmonics(combine("cosine"), combine("sine"))


def _compensation_comparison(
    observed,
    latitude,
    longitude,
    *,
    radius,
    body,
    frame,
    topography,
    choices,
    balance,
    G,
    block_size=64,
):
    """Compare complete exterior thin-shell corrections at the same sites.

    Parameters
    ----------
    observed : ObservationVector
        Inward-positive global gravity anomaly already evaluated at the
        declared sites, before applying any of these mass corrections.
    latitude, longitude : pint.Quantity
        Aligned vectors of geocentric latitude and east longitude.
    radius : pint.Quantity
        Positive, fixed common geocentric evaluation radius.
    body, frame : str
        Explicit central body and body-fixed frame shared by all inputs.
    topography : iterable
        Thin shell tuples (ID, radius, signed surface-mass Harmonics, unit)
        as for _exterior_shell_potentials; all in a common degree band.
    choices : mapping
        Exactly two labelled compensation alternatives in comparison order.
        Each supplies signed surface-mass shells, below the topography.
        Layer IDs distinct within each combined topography and alternative.
    balance : {'global', 'column'}
        Require full compensation of integrated degree-zero mass ('global')
        or of all angular mass coefficients per solid angle ('column').
        No compensation depth, density or mass assumption is inferred.
    G : pint.Quantity
        Positive gravitational constant in physical units.
    block_size : int, optional
        Paired synthesis block size.

    Returns
    -------
    _CompensationComparison
        Original labelled observation, topographic signed attraction,
        Bouguer residual, per-choice shell potentials and mass ledgers,
        signed compensation and total attractions, isostatic residuals
        and right-minus-left contrast in m/s². Both alternatives use the
        identical observation and topographic layers. Missing rows retain
        their mask and do not enter synthesis or residual arithmetic.

    Notes
    -----
    Exterior shell potential harmonics are evaluated by the existing
    shell transfer. Inward attraction at evaluation radius r applies
    (n+1)/r to each potential coefficient. Subtract the signed attraction
    once from the supplied global anomaly; a negative mass therefore
    gives a negative attraction, not an absolute correction. For each
    alternative check signed mass in kg (4*pi times C00 of the angular
    mass harmonics) and retain the full angular mass residual. Right
    anomaly minus left anomaly equals left compensation attraction
    minus right, without subtracting two rounded observed fields.
    Common observed errors cancel in the contrast; shell parameters are
    exact declared assumptions. No slab, finite-thickness, rotation
    model, datum conversion or new physical field is inferred.

    Examples
    --------
    >>> measured = ObservationVector(("p",), Quantity.exact([1]*_ACCELERATION))
    >>> top = ("top", 2*u.m, Harmonics([1], [0]), _MASS_PER_AREA)
    >>> choices = {
    ...     "shallow": [("s", 1*u.m, Harmonics([-4], [0]), _MASS_PER_AREA)],
    ...     "deep": [("d", .5*u.m, Harmonics([-16], [0]), _MASS_PER_AREA)],
    ... }
    >>> result = _compensation_comparison(
    ...     measured, [0]*u.deg, [0]*u.deg, radius=3*u.m,
    ...     body="Earth", frame="F", topography=[top], choices=choices,
    ...     balance="column", G=1*_G)
    >>> result.right_minus_left.values.nominal.magnitude.tolist()
    [0.0]
    """
    if not isinstance(observed, ObservationVector):
        raise TypeError("Expected labelled observed anomaly")
    _label(body)
    _label(frame)
    if balance not in ("global", "column"):
        raise ValueError("Expected explicit complete mass balance policy")
    if not isinstance(choices, Mapping) or len(choices) != 2:
        raise ValueError("Supply exactly two labelled compensation choices")
    for identity in choices:
        _label(identity)
    if type(block_size) is not int or block_size < 1:
        raise ValueError("Expected positive synthesis block size")
    r, g = _scalar(radius, u.m), _scalar(G, _G)
    if min(r, g) <= 0:
        raise ValueError("Expected positive radius and G")
    mask = np.asarray(observed.mask)
    ids = observed.ids

    def angle(value):
        raw = magnitude_in(value, u.rad)
        a = np.asarray(raw)
        if (
            np.ma.isMaskedArray(raw)
            or a.dtype.kind not in "fiu"
            or a.shape != mask.shape
            or not np.isfinite(a[~mask]).all()
        ):
            raise ValueError("Invalid paired angular support")
        return a.astype(float)

    phi, lam = angle(latitude), angle(longitude)
    if np.any(abs(phi[~mask]) > np.pi / 2):
        raise ValueError("Invalid geocentric latitude")
    observed_values = observed.values.to(_ACCELERATION)

    def exact(array):
        return ObservationVector(ids, Quantity.exact(array * _ACCELERATION), mask)

    def corrections(layers):
        layers = tuple(layers)
        transferred = _exterior_shell_potentials(layers, evaluation_radius=radius, G=G)
        out = []
        for (identity, a, mass, unit), potential in zip(
            layers, transferred, strict=True
        ):
            p = potential[-1]
            angular = _angular_mass(a, mass, unit)
            integrated = 4 * np.pi * angular.cosine[0]
            if not np.isfinite(integrated):
                raise ValueError("Unrepresentable shell mass")
            sampled = np.zeros(len(ids))
            if (~mask).any():
                sampled[~mask] = synthesis(
                    p,
                    phi[~mask],
                    lam[~mask],
                    degree_weights=(np.arange(p.degree + 1) + 1) / r,
                    block_size=block_size,
                )
            out.append(
                _ShellCorrection(
                    identity,
                    a,
                    mass,
                    unit,
                    angular,
                    integrated * u.kg,
                    p,
                    exact(sampled),
                )
            )
        return tuple(out)

    def aggregate(layers, negative=()):
        rows = [layer.attraction.values.nominal.m_as(_ACCELERATION) for layer in layers]
        rows.extend(
            -layer.attraction.values.nominal.m_as(_ACCELERATION) for layer in negative
        )
        return exact(np.fromiter(map(fsum, zip(*rows, strict=True)), float))

    def residual(attraction):
        q = Quantity.stack(
            Quantity.exact(0 * _ACCELERATION)
            if m
            else observed_values[i] - attraction.values[i]
            for i, m in enumerate(mask)
        )
        return ObservationVector(ids, q, mask)

    top = corrections(topography)
    top_attraction = aggregate(top)
    degree = top[0].surface_mass.degree
    top_ids = {layer.identity for layer in top}
    min_top_radius = min(_scalar(layer.radius, u.m) for layer in top)
    alternatives = []
    for identity, layers in choices.items():
        comp = corrections(layers)
        if any(
            layer.identity in top_ids
            or layer.surface_mass.degree != degree
            or _scalar(layer.radius, u.m) >= min_top_radius
            for layer in comp
        ):
            raise ValueError("Incompatible compensation identities, degree or depth")
        net = _balance(top + comp, balance)
        total = aggregate(top + comp)
        alternatives.append(
            _CompensationChoice(
                identity,
                comp,
                net,
                4 * np.pi * net.cosine[0] * u.kg,
                aggregate(comp),
                total,
                residual(total),
            )
        )
    left, right = alternatives
    contrast = aggregate(left.layers, negative=right.layers)
    return _CompensationComparison(
        body,
        frame,
        r * u.m,
        g * _G,
        phi * u.rad,
        lam * u.rad,
        balance,
        observed,
        top,
        top_attraction,
        residual(top_attraction),
        left,
        right,
        contrast,
    )
