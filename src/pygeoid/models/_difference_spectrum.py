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
    potential: u.Quantity
    radial: u.Quantity


def _difference_spectrum(left, right, *, evaluation_radius, **alignment):
    a, b = _align_pair(left, right, **alignment)
    da, _, cross, diff, corr = _paired_power(a, b, complete=True)
    degree, p, g, _, _ = _physical_amplitude(
        a, evaluation_radius, da.degree, np.sqrt(diff)
    )
    return _DifferenceSpectrum(degree, cross, diff, corr, p, g)
