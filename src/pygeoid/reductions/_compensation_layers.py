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


def _radial_scale(radial, a, r, powers):
    """Split exterior (a/r)**powers into a mantissa and binary exponent."""
    mantissa, exponent = np.frexp(radial)
    tiny = np.flatnonzero(radial < np.finfo(float).tiny)
    if tiny.size:
        # Recompute only subnormal factors. Rounding them before scaling
        # the coefficient can erase a representable potential. Square and
        # multiply normalised mantissas, accumulating the exponent separately.
        base, target, powers = np.broadcast_arrays(
            np.asarray(a)[..., None], np.asarray(r)[..., None], powers
        )
        for i in tiny:
            x, ex = frexp(base.flat[i])
            y, ey = frexp(target.flat[i])
            factor, shift = x / y, ex - ey
            n = int(powers.flat[i])
            value, scale = 1.0, 0
            while n:
                if n % 2:
                    value, extra = frexp(value * factor)
                    scale += shift + extra
                factor, extra = frexp(factor * factor)
                shift = 2 * shift + extra
                n //= 2
            mantissa.flat[i] = value
            exponent.flat[i] = scale
    return mantissa, exponent


def _exterior_shell_potentials(layers, *, evaluation_radius, G):
    """Return signed per-layer exterior potential harmonics at a fixed radius.

    Each layer is (ID, radius, Harmonics, surface_mass_unit), with the
    coefficients in the stated mass/area unit, e.g. g/cm³ times km.
    Supply already formed surface-mass harmonics in the fully normalised
    real, phase-free basis. Density and thickness fields are not multiplied
    coefficient by coefficient. All layers must have the same degree band,
    distinct IDs, and positive radii no greater than the evaluation radius.

    Return (ID, original layer radius, original evaluation radius,
    original surface-mass unit, potential Harmonics) for each input layer
    in order. Potential coefficients have magnitudes in m²/s² at the
    specified radius, not dimensionless gravity coefficients or RMS by
    degree. They preserve signs and all orders. Positive surface mass
    gives positive gravitational potential; G must be a positive physical
    gravitational constant with units m³/(kg s²).

    For degree n, shell radius a, and evaluation radius r, multiply the
    mass-per-area coefficient by 4π G a² (a/r)^n / ((2n+1) r).
    This is the exterior thin-shell approximation; no elastic response,
    finite-thickness correction, rotation or inferred compensation is added.
    """
    from thegeodesy.gravity import radial_factors
    from thegeodesy.numerics import Harmonics

    r = _scalar(evaluation_radius, u.m)
    g = _scalar(G, u.m**3 / (u.kg * u.s**2))
    if not np.isfinite([r, g]).all() or min(r, g) <= 0:
        raise ValueError("Expected positive evaluation radius and G")
    results = []
    seen = set()
    degree = None
    for identity, radius, mass, unit in layers:
        a = _scalar(radius, u.m)
        if (
            not isinstance(identity, str)
            or not identity.strip()
            or identity in seen
            or not 0 < a <= r
            or not isinstance(mass, Harmonics)
            or (degree is not None and mass.degree != degree)
            or not isinstance(unit, u.Unit)
        ):
            raise ValueError("Invalid shell identity, exterior radius or degree band")
        seen.add(identity)
        degree = mass.degree
        conversion = _scalar(1 * unit, u.kg / u.m**2)
        if not np.isfinite(conversion) or conversion <= 0:
            raise ValueError("Invalid surface-mass unit")
        n = np.arange(degree + 1)
        packed = np.repeat(n, n + 1)
        # Combine binary exponents for G a²/r and the unit conversion
        # before applying each degree and signed mass coefficient.
        (am, ae), (rm, re), (gm, ge), (um, ue) = map(frexp, (a, r, g, conversion))
        radial = radial_factors(degree, evaluation_radius, reference_radius=radius)
        dm, de = _radial_scale(radial, a, r, n)
        scale = (4 * np.pi * gm * am**2 * um / rm) * dm / (2 * n + 1)
        exponent = ge + 2 * ae + ue - re + de

        def transfer(values):
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite surface-mass coefficient")
            mantissa, exp = np.frexp(values)
            with np.errstate(over="raise", invalid="raise"):
                result = np.ldexp(mantissa * scale[packed], exp + exponent[packed])
            if np.any((values != 0) & (result == 0)) or not np.isfinite(result).all():
                raise ValueError("Unrepresentable shell potential")
            return result

        potential = Harmonics(transfer(mass.cosine), transfer(mass.sine))
        results.append((identity, radius, evaluation_radius, unit, potential))
    if not results:
        raise ValueError("Expected at least one thin shell")
    return tuple(results)
