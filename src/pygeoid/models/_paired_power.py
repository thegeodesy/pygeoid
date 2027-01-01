"""Degree spectra of two explicitly aligned complete fields."""

from math import fsum

import numpy as np
from thegeodesy.numerics import harmonic_index, harmonic_size

from ._degree_power import _degree_power
from ._model import GravityModel


def _paired_power(left, right, *, complete):
    """Return marginal, signed cross, difference power and correlation."""
    if (
        not isinstance(left, GravityModel)
        or not isinstance(right, GravityModel)
        or complete is not True
    ):
        raise ValueError("Explicit complete support required")
    for key in (
        "body",
        "frame",
        "tide_system",
        "gm",
        "radius",
        "degree",
        "first_degree",
    ):
        if getattr(left, key) is None or getattr(left, key) != getattr(right, key):
            raise ValueError("Inputs must already be aligned")
    if any(
        m.source and any("omitted" in note.lower() for note in m.source.notes)
        for m in (left, right)
    ):
        raise ValueError("Omitted support")
    a, b = _degree_power(left), _degree_power(right)
    cross = np.empty_like(a.power)
    diff = np.empty_like(a.power)
    corr = np.full_like(a.power, np.nan)
    for i, n in enumerate(a.degree):
        lo, hi = harmonic_index(int(n), 0), harmonic_size(int(n))
        x, y = (
            np.concatenate(
                (m.coefficients.cosine[lo:hi], m.coefficients.sine[lo + 1 : hi])
            )
            for m in (left, right)
        )
        if a.amplitude[i] and b.amplitude[i]:
            # A dot product on normalised rows can lose a small residual
            # between cancelling terms. Sum the signed products directly.
            smaller, larger = sorted((a.amplitude[i], b.amplitude[i]))
            if smaller < float(np.finfo(float).tiny) / float(larger):
                # Subnormal individual products can all round to zero.
                # Compute the correlation first, then scale only once.
                value = fsum((x / a.amplitude[i]) * (y / b.amplitude[i]))
                cross[i] = (value * larger) * smaller
            else:
                cross[i] = fsum(x * y)
                value = (cross[i] / smaller) / larger
            corr[i] = np.clip(value, -1, 1)
        else:
            cross[i] = 0
        d = x - y
        s = np.max(abs(d))
        with np.errstate(over="ignore", under="ignore"):
            diff[i] = 0 if s == 0 else (s * np.linalg.norm(d / s)) ** 2
        if (
            not np.isfinite(diff[i])
            or (s and diff[i] == 0)
            or not np.isfinite(cross[i])
        ):
            raise ValueError("Unrepresentable power")
    return a, b, cross, diff, corr
