"""First-order depth responses of a mass-conserving harmonic thin shell."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models._model import _label

from ._slab_responses import _real


@dataclass(frozen=True, slots=True, eq=False)
class _CompensationDepthModes:
    """Signed response coefficients at a fixed exterior evaluation radius.

    Attributes
    ----------
    layer : tuple
        Original identified exterior thin-shell potential declaration.
    inward : Harmonics
        Nominal inward acceleration coefficients in m/s².
    potential_responses, inward_responses : mapping of str to Harmonics
        Signed depth response coefficients per declared source amplitude,
        in m²/s² and m/s² respectively, at the same evaluation radius.
    mass_responses : mapping of str to pint.Quantity
        Exactly zero integrated mass response (kg) per source amplitude.
    """

    layer: tuple
    inward: Harmonics
    potential_responses: Mapping[str, Harmonics]
    inward_responses: Mapping[str, Harmonics]
    mass_responses: Mapping[str, u.Quantity]


def _compensation_depth_modes(layer, *, depth_modes):
    r"""Propagate a common positive-inward depth mode at constant shell mass.

    Parameters
    ----------
    layer : tuple
        Existing transferred harmonic layer declaration (identity, shell
        radius a, exterior evaluation radius r, original surface-mass
        coefficient unit, potential Harmonics). The supplied potential
        coefficients are already evaluated at r in m²/s², not gravity
        coefficients or degree RMS. Use the real fully normalised,
        phase-free convention of the exterior thin-shell transfer.
    depth_modes : mapping of str to pint.Quantity
        Explicit signed scalar depth directions in length units per source
        mode. A positive perturbation increases depth, reducing shell
        radius. The same direction affects every degree and order.

    Returns
    -------
    _CompensationDepthModes
        Original layer, nominal inward acceleration, and signed potential,
        inward acceleration and integrated mass responses. No covariance
        or independent source assumption is inferred.

    Notes
    -----
    Hold the entire angular mass distribution (all coefficients of
    :math:`a^2\sigma`) fixed, including total mass :math:`4\pi a^2\sigma_{00}`.
    Total mass alone would not determine higher-degree responses. Hold G,
    geocentric evaluation radius and angles, body frame, depth datum,
    and all other layers fixed. Surface mass per area therefore changes
    as the shell relocates; no density or thickness law is inferred.

    The exterior thin-shell transfer gives :math:`V_{nm}\propto a^n`
    under these constraints. For positive-inward depth direction dd,
    :math:`dV_{nm}=-nV_{nm}\,dd/a`. Inward radial acceleration is
    :math:`(n+1)V_{nm}/r`, so its response uses the same factor on dV.
    The degree-zero invariant is exact, irrespective of the sign of the
    original compensating mass. At the exterior boundary a nonzero
    symmetric depth mode is not supported, because its outward direction
    would enter the shell. No new shell potential or isostatic correction
    is calculated, no finite-thickness, interior, normal or rotational
    field is inferred.

    Examples
    --------
    >>> mass_unit = u.kg/u.m**2
    >>> layer = ("root", 2*u.m, 4*u.m, mass_unit,
    ...          Harmonics([-1,0,0,2,0,0], [0]*6))
    >>> result = _compensation_depth_modes(layer, depth_modes={"root": 1*u.m})
    >>> result.potential_responses["root"].cosine[[0,3]].tolist()
    [0.0, -2.0]
    >>> result.inward_responses["root"].cosine[[0,3]].tolist()
    [0.0, -1.5]
    """
    if not isinstance(layer, (tuple, list)) or len(layer) != 5:
        raise ValueError("Expected an existing transferred harmonic layer")
    identity, radius, target, mass_unit, potential = layer
    _label(identity)
    a, r = _real(radius, u.m), _real(target, u.m)
    if (
        a.ndim
        or r.ndim
        or not np.isfinite([a, r]).all()
        or not 0 < a <= r
        or not isinstance(potential, Harmonics)
        or potential.degree > 2190
        or not isinstance(mass_unit, u.Unit)
    ):
        raise ValueError("Invalid exterior layer geometry or harmonic support")
    scale = _real(1 * mass_unit, u.kg / u.m**2)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Expected a surface-mass unit")
    if not isinstance(depth_modes, Mapping) or not depth_modes:
        raise ValueError("Expected explicitly labelled depth directions")
    for key in depth_modes:
        _label(key)
    n = np.repeat(np.arange(potential.degree + 1), np.arange(1, potential.degree + 2))
    degree = n.astype(np.longdouble)
    inward_factor = (degree + 1) / np.longdouble(r)

    def scaled(weight):
        def channel(values):
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                out = (values.astype(np.longdouble) * weight).astype(float)
            if not np.isfinite(out).all() or np.any(
                (values != 0) & (weight != 0) & (out == 0)
            ):
                raise ValueError("Unrepresentable shell depth response")
            # Canonicalise zeros, including signed degree-zero cancellation.
            out[out == 0] = 0
            return out

        return Harmonics(channel(potential.cosine), channel(potential.sine))

    potential_responses, inward_responses, mass_responses = {}, {}, {}
    for key, direction in depth_modes.items():
        d = _real(direction, u.m)
        if d.ndim or not np.isfinite(d) or (a == r and d != 0):
            raise ValueError("Invalid or non-tangent exterior depth direction")
        weight = -degree * np.longdouble(d) / np.longdouble(a)
        potential_responses[key] = scaled(weight)
        inward_responses[key] = scaled(weight * inward_factor)
        mass_responses[key] = 0 * u.kg
    return _CompensationDepthModes(
        tuple(layer),
        scaled(inward_factor),
        MappingProxyType(potential_responses),
        MappingProxyType(inward_responses),
        MappingProxyType(mass_responses),
    )
