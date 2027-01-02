"""Cross spectra after explicitly separate degree transfers."""

from typing import NamedTuple

import numpy as np

from ._degree_filter import _degree_filter
from ._difference_spectrum import _readonly
from ._model_pair import _align_pair
from ._paired_power import _paired_power


class _CrossSpectrum(NamedTuple):
    degree: np.ndarray
    left_factors: np.ndarray
    right_factors: np.ndarray
    left_power: np.ndarray
    right_power: np.ndarray
    cross: np.ndarray
    correlation: np.ndarray
    coherence: np.ndarray


def _cross_spectrum(
    left,
    right,
    *,
    min_degree,
    max_degree,
    gm,
    radius,
    complete,
    left_factors,
    right_factors,
):
    """Compare two fields on a common band after separate degree transfers.

    Parameters
    ----------
    left, right : GravityModel
        Static fields of the same body with matching known frame and
        permanent tide system, in the canonical fully normalised basis.
    min_degree, max_degree : int
        Inclusive common degree band, including low degrees if selected.
    gm, radius : pint.Quantity
        Common gravitational parameter in m³/s² and expansion radius in m,
        or equivalent units. Both are positive scalars.
    complete : tuple of bool
        Explicit complete support for both models, (True, True). Unknown
        or declared omitted support is refused, even with zero multipliers.
    left_factors, right_factors : array-like
        Finite, dimensionless signed degree multipliers in ascending order,
        one per degree of the selected common band for each model.

    Returns
    -------
    _CrossSpectrum
        Read-only degree labels, both applied transfers, marginal powers,
        signed cross-power, signed correlation and magnitude-squared
        coherence. All results are dimensionless. Both normalised measures
        are NaN when either filtered degree norm vanishes.

    Raises
    ------
    ValueError
        If the support, conventions, band or transfers are invalid, or the
        aligned/filtered coefficients or paired powers are unrepresentable.

    Notes
    -----
    Rescale to the common GM and radius first, then apply the separate
    multipliers to each full real coefficient row (excluding inactive
    zonal sine). Cross-power is the signed dot product. Correlation is
    cross-power divided by the product of the two row norms; coherence is
    its square. A negative multiplier reverses the sign of correlation,
    not the coherence. A zero multiplier yields declared zero power,
    not an observation of unknown support. No inference of degree-zero or
    degree-one conventions, statistical covariance or physical field
    amplitudes is made.

    Examples
    --------
    >>> from thegeodesy import u
    >>> from thegeodesy.numerics import Harmonics
    >>> from pygeoid.models import GravityModel
    >>> m = GravityModel(name="Synthetic", body="Earth", frame="F",
    ...     tide_system="zero-tide", gm=8*u.m**3/u.s**2, radius=2*u.m,
    ...     coefficients=Harmonics([1], [0]))
    >>> result = _cross_spectrum(m, m, min_degree=0, max_degree=0,
    ...     gm=m.gm, radius=m.radius, complete=(True, True),
    ...     left_factors=[2], right_factors=[-3])
    >>> result.cross.tolist(), result.correlation.tolist(), result.coherence.tolist()
    ([-6.0], [-1.0], [1.0])
    """
    a, b = _align_pair(
        left,
        right,
        min_degree=min_degree,
        max_degree=max_degree,
        gm=gm,
        radius=radius,
        complete=complete,
    )
    degree = np.arange(a.first_degree, a.degree + 1)
    a = _degree_filter(a, degree, left_factors, complete=True)
    b = _degree_filter(b, degree, right_factors, complete=True)
    pa, pb, cross, _, corr = _paired_power(a, b, complete=True)
    with np.errstate(under="ignore"):
        coherence = np.square(corr)
    return _CrossSpectrum(
        *map(
            _readonly,
            (
                pa.degree,
                np.array(left_factors, copy=True),
                np.array(right_factors, copy=True),
                pa.power,
                pb.power,
                cross,
                corr,
                coherence,
            ),
        )
    )
