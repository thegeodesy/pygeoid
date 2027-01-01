"""Physical differences on a caller-selected common expansion band."""

from typing import NamedTuple

import numpy as np
from thegeodesy import u

from ._degree_amplitude import _physical_amplitude
from ._model_pair import _align_pair
from ._paired_power import _paired_power


class _DifferenceSpectrum(NamedTuple):
    degree: np.ndarray
    cross: np.ndarray
    difference: np.ndarray
    correlation: np.ndarray
    potential: u.Quantity | None
    radial: u.Quantity | None


def _difference_spectrum(left, right, *, evaluation_radius, **alignment):
    a, b = _align_pair(left, right, **alignment)
    da, _, cross, diff, corr = _paired_power(a, b, complete=True)
    degree, p, g = da.degree, None, None
    if evaluation_radius is not None:
        degree, p, g, _, _ = _physical_amplitude(
            a, evaluation_radius, da.degree, np.sqrt(diff)
        )
    return _DifferenceSpectrum(*map(_readonly, (degree, cross, diff, corr, p, g)))


class _ModelSpectrum(NamedTuple):
    degree: np.ndarray
    power: np.ndarray
    amplitude: np.ndarray
    potential: u.Quantity | None
    radial: u.Quantity | None


def _readonly(value):
    if value is not None:
        a = value.magnitude if isinstance(value, u.Quantity) else value
        a.flags.writeable = False
    return value


def _model_spectrum(model, evaluation_radius):
    from ._degree_power import _degree_power

    spectrum = _degree_power(model)
    p = g = None
    if evaluation_radius is not None:
        _, p, g, _, _ = _physical_amplitude(
            model, evaluation_radius, spectrum.degree, spectrum.amplitude
        )
    return _ModelSpectrum(*map(_readonly, (*spectrum, p, g)))
