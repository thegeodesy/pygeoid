"""Residual exterior monopole with explicit reference mass."""

from fractions import Fraction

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
