"""Cumulative and tail root mean square over explicit degree support."""

from collections.abc import Mapping, Set
from typing import NamedTuple

import numpy as np
from thegeodesy import u

from ._difference_spectrum import _DifferenceSpectrum, _ModelSpectrum, _readonly


class _DegreeRMS(NamedTuple):
    cumulative: u.Quantity
    tail: u.Quantity


class _CumulativeDegreePower(NamedTuple):
    degree: np.ndarray
    available: np.ndarray
    cumulative_count: np.ndarray
    tail_count: np.ndarray
    amplitude: _DegreeRMS
    potential: _DegreeRMS | None
    radial: _DegreeRMS | None
    gap_policy: str


def _degrees(values):
    if isinstance(values, (str, bytes, Mapping, Set)) or hasattr(values, "units"):
        raise ValueError("Expected ordered numerical degree labels")
    raw = np.asarray(values)
    if (
        np.ma.is_masked(values)
        or raw.dtype.kind not in "iu"
        or raw.ndim != 1
        or any(isinstance(n, (bool, np.bool_)) for n in values)
        or not raw.size
        or np.any(raw < 0)
        or np.any(raw > 2190)
        or np.any(raw[1:] <= raw[:-1])
    ):
        raise ValueError("Expected strictly increasing degree labels")
    return raw.astype(int, copy=True)


def _cumulative_degree_power(spectrum, *, degrees, available, gap_policy):
    """Accumulate dimensionless and physical RMS over declared support.

    Parameters
    ----------
    spectrum : _ModelSpectrum or _DifferenceSpectrum
        Existing degree or difference spectrum, including optional
        potential and radial-acceleration amplitudes.
    degrees : array-like of int
        Strictly increasing selected degree labels. Only these degrees
        belong to the requested band(s); no intermediate labels are
        inferred. A degree marked available must exist in the spectrum.
    available : array-like of bool
        Availability declaration in selected degree order. False excludes
        unavailable support, distinct from observed zero power.
    gap_policy : {'propagate', 'skip'}
        'propagate' leaves a prefix or tail containing any declared
        unavailable degree unknown (NaN). 'skip' accumulates only
        available degrees, not a zero-filled complete field. A range
        with no available degrees is unknown under either policy.

    Returns
    -------
    _CumulativeDegreePower
        Ordered degree labels, availability and prefix/tail counts, plus
        inclusive cumulative and tail RMS for each selected degree.
        Amplitude is dimensionless; potential and radial acceleration
        retain their physical units, or None when absent in the input.
        All arrays are read-only.

    Notes
    -----
    For an interval of orthogonal degree terms, RMS is the square root
    of the sum of squared degree amplitudes. Use forward and reverse
    hypot accumulation, never subtract two cumulative powers to obtain
    a small tail after a dominant leading degree. No degree weighting,
    physical scaling, omitted-support zero synthesis or uncertainty
    propagation is inferred.

    Examples
    --------
    >>> from thegeodesy.numerics import Harmonics
    >>> from pygeoid.models import GravityModel
    >>> m = GravityModel(name="M", body="Earth", tide_system=None,
    ...     gm=4*u.m**3/u.s**2, radius=2*u.m,
    ...     coefficients=Harmonics([3, 4, 0], [0, 0, 0]))
    >>> result = _cumulative_degree_power(
    ...     m.degree_spectrum(), degrees=[0, 1], available=[True, True],
    ...     gap_policy="propagate")
    >>> result.amplitude.cumulative.magnitude.tolist()
    [3.0, 5.0]
    >>> result.amplitude.tail.magnitude.tolist()
    [5.0, 4.0]
    """
    if not isinstance(spectrum, (_ModelSpectrum, _DifferenceSpectrum)):
        raise TypeError("Expected an existing degree spectrum")
    requested, source = _degrees(degrees), _degrees(spectrum.degree)
    flags = np.asarray(available)
    if (
        np.ma.is_masked(available)
        or hasattr(available, "units")
        or flags.dtype != bool
        or flags.shape != requested.shape
        or gap_policy not in ("propagate", "skip")
    ):
        raise ValueError("Expected explicit availability and gap policy")
    flags = flags.copy()
    positions = {degree: i for i, degree in enumerate(source)}
    if any(d not in positions for d in requested[flags]):
        raise ValueError("Available requested degree not in source spectrum")
    indices = [positions[d] for d in requested[flags]]
    count = np.cumsum(flags)
    tail_count = np.cumsum(flags[::-1])[::-1].copy()
    prefix_ok, tail_ok = count > 0, tail_count > 0
    if gap_policy == "propagate":
        prefix_ok &= count == np.arange(1, len(flags) + 1)
        tail_ok &= tail_count == np.arange(len(flags), 0, -1)

    def accumulate(raw, unit, *, power=False):
        if isinstance(raw, u.Quantity):
            if not raw.is_compatible_with(unit):
                raise ValueError("Incompatible spectrum units")
            values = raw.m_as(unit)
        else:
            values = raw
        if (
            np.ma.is_masked(values)
            or np.asarray(values).dtype.kind not in "fiu"
            or np.shape(values) != source.shape
        ):
            raise ValueError("Invalid spectrum amplitude support")
        selected = np.asarray(values, dtype=float)[indices]
        if not np.isfinite(selected).all() or np.any(selected < 0):
            raise ValueError("Expected finite nonnegative available amplitudes")
        terms = np.zeros(len(flags))
        terms[flags] = np.sqrt(selected) if power else selected
        with np.errstate(over="ignore", invalid="ignore"):
            prefix = np.hypot.accumulate(terms)
            tail = np.hypot.accumulate(terms[::-1])[::-1]
        if not np.isfinite(prefix).all() or not np.isfinite(tail).all():
            raise ValueError("Unrepresentable cumulative RMS")
        prefix[~prefix_ok] = np.nan
        tail[~tail_ok] = np.nan
        return _DegreeRMS(_readonly(prefix * unit), _readonly(tail.copy() * unit))

    amplitude = (
        accumulate(spectrum.amplitude, u.dimensionless)
        if isinstance(spectrum, _ModelSpectrum)
        else accumulate(spectrum.difference, u.dimensionless, power=True)
    )
    if (spectrum.potential is None) != (spectrum.radial is None):
        raise ValueError("Incomplete physical spectrum")
    potential = radial = None
    if spectrum.potential is not None:
        if not all(
            isinstance(q, u.Quantity) for q in (spectrum.potential, spectrum.radial)
        ):
            raise ValueError("Expected physical spectrum units")
        potential = accumulate(spectrum.potential, u.m**2 / u.s**2)
        radial = accumulate(spectrum.radial, u.m / u.s**2)
    return _CumulativeDegreePower(
        *map(_readonly, (requested, flags, count, tail_count)),
        amplitude,
        potential,
        radial,
        gap_policy,
    )
