"""Signed density-only contrasts of two exterior spherical layer fields."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
from thegeodesy import u

from pygeoid.models._model import _label

from ._shell_modes import _shell_modes, _ShellModes
from ._slab_responses import _real

_DENSITY = u.kg / u.m**3
_ACC = u.m / u.s**2


@dataclass(frozen=True, slots=True, eq=False)
class _ShellDensityContrast:
    """Original layer responses and their signed contrast at fixed geometry.

    Attributes
    ----------
    left, right : _ShellModes
        Existing nominal inward exterior attractions and masses, and
        source-keyed density responses for each operand.
    contrast : _ShellModes
        Left-minus-right inward acceleration (m/s²), mass (kg), and
        signed responses in corresponding units per declared source mode.
        A shared label is subtracted before any uncertainty calculation.
    """

    left: _ShellModes
    right: _ShellModes
    contrast: _ShellModes


def _shell_density_contrast(
    left_radii,
    left_density,
    right_radii,
    right_density,
    *,
    evaluation_radius,
    gravitational_constant,
    left_modes,
    right_modes,
):
    r"""Compose two fixed spherical layer fields and their density modes.

    Parameters
    ----------
    left_radii, right_radii : pint.Quantity
        Ordered spherical face vectors in metres for each stack. Geometry
        may differ, but all faces are fixed and each stack is concentric.
    left_density, right_density : pint.Quantity
        Signed uniform density or density contrasts (kg/m³) per layer,
        between consecutive faces of the corresponding stack.
    evaluation_radius : pint.Quantity
        Common scalar or one-dimensional geocentric evaluation radius in
        metres, on or exterior to both stacks.
    gravitational_constant : pint.Quantity
        Common positive scalar G in m³/(kg s²).
    left_modes, right_modes : mapping of str to pint.Quantity
        Each label defines a signed density response vector (kg/m³ per
        source mode) matching its operand's layers. The same label denotes
        the same physical source and signs are combined. A label absent
        from one operand has zero response there, not a missing density
        observation. Declare at least one mode across the pair. No
        uncertainties or correlations are inferred from the labels alone.

    Returns
    -------
    _ShellDensityContrast
        Original results of the existing layer-mode evaluator and their
        signed contrast on the common exterior support. Source labels
        retain first appearance order (left, then previously unseen right).

    Notes
    -----
    For each fixed uniform shell from a to b the mass is
    :math:`4\pi\rho(b^3-a^3)/3`, and the exterior inward acceleration is
    :math:`GM/r^2`. The density response replaces rho by its signed mode.
    Use the same existing shell operation on each side, with explicit
    zero face and evaluation-radius directions. Then subtract the two
    rounded fields and signed mode responses; exactly equal inputs
    cancel exactly. This does not recover small differences lost in the
    existing rounded constituent results. No interior approximation,
    lateral density, rotation, normal field, or covariance is inferred.

    Examples
    --------
    >>> r = [1, 2]*u.m
    >>> d = [3]*_DENSITY
    >>> g = 1*u.m**3/u.kg/u.s**2
    >>> result = _shell_density_contrast(
    ...     r, d, r, d, evaluation_radius=2*u.m, gravitational_constant=g,
    ...     left_modes={"shared": [1]*_DENSITY},
    ...     right_modes={"shared": [1]*_DENSITY})
    >>> float(result.contrast.attraction.m_as(_ACC))
    0.0
    >>> float(result.contrast.responses["shared"].m_as(_ACC))
    0.0
    """
    if (
        not isinstance(left_modes, Mapping)
        or not isinstance(right_modes, Mapping)
        or not (left_modes or right_modes)
    ):
        raise ValueError("Expected explicitly labelled density modes")
    labels = tuple(dict.fromkeys((*left_modes, *right_modes)))
    for key in labels:
        _label(key)

    def evaluate(radii, density, directions):
        faces = _real(radii, u.m)
        rho = _real(density, _DENSITY)
        fixed = np.zeros(faces.shape) * u.m
        zero = np.zeros(rho.shape) * _DENSITY
        modes = {key: (directions.get(key, zero), fixed, 0 * u.m) for key in labels}
        return _shell_modes(
            radii,
            density,
            evaluation_radius=evaluation_radius,
            gravitational_constant=gravitational_constant,
            modes=modes,
        )

    left = evaluate(left_radii, left_density, left_modes)
    right = evaluate(right_radii, right_density, right_modes)

    def difference(a, b, unit):
        with np.errstate(over="ignore", invalid="ignore"):
            value = a.m_as(unit) - b.m_as(unit)
        if not np.isfinite(value).all():
            raise ValueError("Unrepresentable signed shell contrast")
        return value * unit

    contrast = _ShellModes(
        difference(left.attraction, right.attraction, _ACC),
        MappingProxyType(
            {
                key: difference(left.responses[key], right.responses[key], _ACC)
                for key in labels
            }
        ),
        difference(left.mass, right.mass, u.kg),
        MappingProxyType(
            {
                key: difference(
                    left.mass_responses[key], right.mass_responses[key], u.kg
                )
                for key in labels
            }
        ),
    )
    return _ShellDensityContrast(left, right, contrast)
