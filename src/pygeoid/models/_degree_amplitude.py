"""Physical degree RMS amplitudes at an explicit exterior sphere."""

from decimal import Context, Decimal, localcontext

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in

from ._degree_power import _degree_power
from ._model import GravityModel


def _transfers(model, radius, degrees):
    # Form the whole transfer before rounding. The isolated power of R/r
    # can underflow even when the potential and its derivative are finite.
    v = np.empty(len(degrees))
    radial = np.empty_like(v)
    with localcontext(Context(prec=36)):
        r = Decimal.from_float(float(radius))
        ratio = Decimal.from_float(float(model.radius.magnitude)) / r
        value = (
            Decimal.from_float(float(model.gm.magnitude)) / r * ratio ** int(degrees[0])
        )
        for i, n in enumerate(degrees):
            v[i] = float(value)
            radial[i] = float(-(int(n) + 1) * value / r)
            value *= ratio
    return v, radial


def _degree_amplitude(model, radius):
    """Return degree labels, potential RMS, radial RMS and signed transfers."""
    if not isinstance(model, GravityModel):
        raise TypeError("Expected a GravityModel")
    d = _degree_power(model)
    return _physical_amplitude(model, radius, d.degree, d.amplitude)


def _physical_amplitude(model, radius, degree, amplitude):
    """Scale a degree norm only after forming the requested field."""
    raw = magnitude_in(radius, u.m)
    r = np.asarray(raw)
    if (
        np.ma.is_masked(raw)
        or r.ndim
        or r.dtype.kind not in "fiu"
        or not np.isfinite(r)
        or r < model.radius.magnitude
    ):
        raise ValueError("Expected an exterior scalar radius")
    with np.errstate(over="ignore", under="ignore"):
        v, radial = _transfers(model, r, degree)
        potential = amplitude * v
        acceleration = amplitude * abs(radial)
    if (
        any(not np.isfinite(x).all() for x in (v, radial, potential, acceleration))
        or np.any(v == 0)
        or np.any(radial == 0)
        or np.any((amplitude != 0) & ((potential == 0) | (acceleration == 0)))
    ):
        raise ValueError("Unrepresentable physical amplitude or transfer")
    return (
        degree,
        potential * u.m**2 / u.s**2,
        acceleration * u.m / u.s**2,
        v * u.m**2 / u.s**2,
        radial * u.m / u.s**2,
    )
