"""Residual exterior monopole with explicit reference mass."""

from fractions import Fraction
from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in

from ._model import GravityModel, _constant


def _degree_zero(model, gm_ref, radius):
    """Return (GM*C00 - GM_ref)/r in m²/s².

    Exact rational arithmetic on represented SI binary64 inputs preserves
    cancellation before division; only the final result is rounded.
    """
    if not isinstance(model, GravityModel) or model.first_degree != 0:
        raise ValueError("Degree zero is excluded")
    gm = _constant(gm_ref, u.m**3 / u.s**2).magnitude
    raw = magnitude_in(radius, u.m)
    r = np.asarray(raw)
    if (
        np.ma.is_masked(raw)
        or r.dtype.kind not in "fiu"
        or not r.size
        or not np.isfinite(r).all()
        or np.any(r <= 0)
    ):
        raise ValueError("Expected finite positive radii")
    numerator = Fraction(float(model.gm.magnitude)) * Fraction(
        float(model.coefficients.cosine[0])
    ) - Fraction(float(gm))
    try:
        out = np.fromiter(
            (float(numerator / Fraction(float(x))) for x in r.flat), float, count=r.size
        ).reshape(r.shape)
    except OverflowError as exc:
        raise ValueError("Unrepresentable residual potential") from exc
    if numerator and np.any(out == 0):
        raise ValueError("Residual potential underflows binary64")
    return out * u.m**2 / u.s**2


def _datum_term(model, gm_ref, radius, *, w0, u0, gamma):
    """Return physical residual potential, datum potential and height offset.

    W(r+h)=W(r)-gamma*h to first order, hence the datum contribution
    is U0-W0. All potentials in m²/s².
    """
    values = []
    for q, unit in (
        (w0, u.m**2 / u.s**2),
        (u0, u.m**2 / u.s**2),
        (gamma, u.m / u.s**2),
    ):
        v = magnitude_in(q, unit)
        if (
            np.ma.is_masked(v)
            or np.ndim(v)
            or np.asarray(v).dtype.kind not in "fiu"
            or not np.isfinite(float(v))
        ):
            raise ValueError("Expected finite scalar reference quantities")
        values.append(float(v))
    w, normal, g = values
    if g <= 0:
        raise ValueError("Normal gravity must be positive")
    physical = _degree_zero(model, gm_ref, radius)
    datum = (normal - w) * u.m**2 / u.s**2
    with np.errstate(over="ignore", invalid="ignore"):
        height = (physical + datum) / (g * u.m / u.s**2)
    if not np.isfinite(height.magnitude).all():
        raise ValueError("Unrepresentable datum height")
    return physical, datum, height


class _DegreeZeroResult(NamedTuple):
    c00: float
    physical_potential: u.Quantity
    w0_minus_u0: u.Quantity
    datum_potential: u.Quantity
    height: u.Quantity


def _consistent_degree_zero(model, gm_ref, radius, *, w0, u0, gamma):
    """Separate declared C00, residual monopole and datum height terms."""
    physical, datum, height = _datum_term(
        model, gm_ref, radius, w0=w0, u0=u0, gamma=gamma
    )
    return _DegreeZeroResult(
        float(model.coefficients.cosine[0]), physical, -datum, datum, height
    )
