"""Explicit, single-step unit conversion of named command results."""

from collections.abc import Mapping, Set
from dataclasses import replace

import numpy as np
from thegeodesy import u
from thegeodesy.data import ObservationVector

_POTENTIAL = u.m**2 / u.s**2
_ACCELERATION = u.m / u.s**2
_CURVATURE = u.s**-2
_CLI_SI = {
    "potential": _POTENTIAL,
    "inward": _ACCELERATION,
    "magnitude": _ACCELERATION,
    **{f"gradient_{axis}": _ACCELERATION for axis in "xyz"},
}
_ALLOWED = {
    _POTENTIAL: (_POTENTIAL,),
    _ACCELERATION: (_ACCELERATION, u.mGal),
    _CURVATURE: (_CURVATURE, u.E),
}


def _command_units(channels, *, units, second_derivatives=()):
    """Prepare existing named SI observation vectors for a gravity table.

    Parameters
    ----------
    channels : mapping of str to ObservationVector
        Unscaled source vectors in their canonical SI units. The existing
        command names identify gravitational potential and acceleration
        (including gradient_x, gradient_y and gradient_z).
    units : mapping of str to pint.Unit
        Requested units in output column order, with the same keys as
        channels. Potential uses m²/s²; acceleration uses m/s² or mGal;
        explicitly supplied second derivatives use s⁻² or Eötvös.
    second_derivatives : iterable of str, optional
        Names of additional, already evaluated scalar second derivatives.
        No such channels are inferred or computed by this operation.

    Returns
    -------
    channels : dict
        Converted labelled vectors in requested column order. Each retains
        its IDs, mask and uncertainty representation.
    units : dict
        Matching target unit objects for the existing field exchange writer,
        which uses these objects for both its header and scalar rendering.

    Raises
    ------
    ValueError
        If names, units, input dimensions or source SI units are invalid,
        including already scaled mGal or Eötvös input.

    Notes
    -----
    Use the original and current nominal units to distinguish unscaled source
    data from already converted data. 1 mGal = 10⁻⁵ m/s² and 1 Eötvös =
    10⁻⁹ s⁻². The command's Cartesian gradient is a first derivative of
    potential, not a gravity-gradient tensor. No sign or frame conversion
    is performed. Missing observations retain their mask; a measured zero
    is not made missing. Passing plain numbers relabelled as SI cannot be
    detected. Reapplying an SI-to-SI identity changes no scale.

    Examples
    --------
    >>> from thegeodesy.metrology import Quantity
    >>> v = ObservationVector(("a", "b"), Quantity.exact([-2, 0]*u.m/u.s**2))
    >>> converted, units = _command_units({"gradient_x": v},
    ...     units={"gradient_x": u.mGal})
    >>> converted["gradient_x"].values.nominal.m_as(units["gradient_x"]).tolist()
    [-200000.0, 0.0]
    """
    if (
        not isinstance(channels, Mapping)
        or not isinstance(units, Mapping)
        or not channels
        or set(channels) != set(units)
        or any(not isinstance(k, str) or not k or k.strip() != k for k in channels)
        or isinstance(second_derivatives, (str, bytes, Mapping, Set))
    ):
        raise ValueError("Invalid named command unit declaration")
    names = tuple(second_derivatives)
    if (
        any(not isinstance(k, str) or not k or k.strip() != k for k in names)
        or len(set(names)) != len(names)
        or set(names) & _CLI_SI.keys()
        or set(names) - channels.keys()
    ):
        raise ValueError("Invalid explicit second derivative names")
    canonical = _CLI_SI | dict.fromkeys(names, _CURVATURE)
    converted = {}
    for name, target in units.items():
        vector = channels[name]
        if name not in canonical or not isinstance(vector, ObservationVector):
            raise ValueError("Unknown command channel or invalid labelled vector")
        si = canonical[name]
        if vector.values.original_unit != si or vector.values.nominal.units != si:
            raise ValueError(f"{name}: expected unscaled SI source unit {si}")
        if not isinstance(target, u.Unit) or target not in _ALLOWED[si]:
            raise ValueError(f"{name}: incompatible or unsupported output unit")
        with np.errstate(over="ignore", invalid="ignore"):
            values = vector.values.to(target)
        if not np.isfinite(values.nominal.magnitude).all():
            raise ValueError(f"{name}: unrepresentable converted values")
        converted[name] = replace(vector, values=values)
    return converted, dict(units)
