"""Explicit thin spherical layer mass balance, not a prescribed Earth model."""

from math import frexp, fsum, ldexp
from numbers import Real

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in


def _scalar(value, unit):
    x = magnitude_in(value, unit)
    if (
        np.ndim(x)
        or np.ma.is_masked(x)
        or np.asarray(x).dtype.kind not in "iuf"
        or not np.isfinite(x)
    ):
        raise ValueError("Expected a finite real shell parameter")
    return float(x)


def _compensation_layers(top_radius, top_height, top_density, layers):
    """Return (ID, radius, signed thickness, density contrast) for each layer.

    Each layer supplies (ID, radius, nonzero density contrast, fraction).
    Mass of a thin shell is 4πr²ρh; fractions describe its compensation.
    """
    r, h, rho = (
        _scalar(v, unit)
        for v, unit in (
            (top_radius, u.m),
            (top_height, u.m),
            (top_density, u.kg / u.m**3),
        )
    )
    if not np.isfinite([r, h, rho]).all() or r <= 0 or rho <= 0:
        raise ValueError("Invalid topographic shell")
    out = []
    previous = r
    fractions = []
    for identity, radius, density, fraction in layers:
        rr = _scalar(radius, u.m)
        dd = _scalar(density, u.kg / u.m**3)
        if (
            not isinstance(identity, str)
            or not identity.strip()
            or identity in [x[0] for x in out]
            or isinstance(fraction, bool)
            or not isinstance(fraction, Real)
            or not np.isfinite(fraction)
            or not 0 < rr < previous
            or dd == 0
            or not 0 <= fraction <= 1
        ):
            raise ValueError("Invalid compensation layer")
        fractions.append(fraction)
        if fsum(fractions) > 1:
            raise ValueError("Compensation exceeds topographic mass")
        # Combine exponents before squaring the radius ratio.
        (a, ea), (b, eb), (c, ec), (d, ed), (e, ee), (f, ef) = map(
            frexp, (r, rr, rho, dd, h, fraction)
        )
        thickness = ldexp(
            -f * (a / b) ** 2 * (c / d) * e, ef + 2 * (ea - eb) + ec - ed + ee
        )
        if thickness == 0 and fraction and h:
            raise ValueError("Unrepresentable compensation thickness")
        out.append((identity, rr * u.m, thickness * u.m, dd * u.kg / u.m**3))
        previous = rr
    return tuple(out)
