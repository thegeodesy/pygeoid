"""Degree powers of one retained fully normalised model."""

from typing import NamedTuple

import numpy as np
from thegeodesy.numerics import harmonic_index, harmonic_size

from ._model import GravityModel


class _DegreePower(NamedTuple):
    degree: np.ndarray
    power: np.ndarray
    amplitude: np.ndarray


def _degree_power(model):
    """Return dimensionless sums of squares and norms over the retained band."""
    if not isinstance(model, GravityModel):
        raise TypeError("Expected a GravityModel")
    degrees = np.arange(int(model.first_degree), model.degree + 1)
    power = np.empty(degrees.size)
    amplitude = np.empty_like(power)
    c, s = model.coefficients.cosine, model.coefficients.sine
    for i, n in enumerate(degrees):
        lo, hi = harmonic_index(int(n), 0), harmonic_size(int(n))
        row = np.concatenate((c[lo:hi], s[lo + 1 : hi]))
        scale = np.max(np.abs(row))
        if scale == 0:
            power[i] = amplitude[i] = 0
            continue
        with np.errstate(over="ignore", under="ignore"):
            amp = scale * np.sqrt(np.sum((row / scale) ** 2))
            p = amp * amp
        if not np.isfinite(p) or p == 0:
            raise ValueError(f"Unrepresentable degree power at {n}")
        amplitude[i], power[i] = amp, p
    return _DegreePower(degrees, power, amplitude)
