"""Recoverable support for a supplied inverse surface load."""

from typing import NamedTuple

import numpy as np
from thegeodesy.numerics import Harmonics

from ._model import _label
from ._water_support import _channels, _flags


class _LoadSupport(NamedTuple):
    solution: object
    reference_identity: str
    recoverable_degrees: tuple[bool, ...]
    reasons: tuple[tuple[str, ...], ...]

    def coefficient_masks(self):
        """Return packed cosine and sine recoverability masks."""
        n = np.arange(len(self.recoverable_degrees))
        cosine = np.repeat(self.recoverable_degrees, n + 1)
        sine = cosine.copy()
        sine[n * (n + 1) // 2] = False
        return cosine, sine


def _factors(value, degree):
    if hasattr(value, "units") or np.ma.isMaskedArray(value):
        raise ValueError("Expected explicit dimensionless numerical factors")
    a = np.asarray(value)
    if (
        a.shape != (degree + 1,)
        or a.dtype.kind not in "fiu"
        or not np.isfinite(a).all()
    ):
        raise ValueError("Expected one finite real factor per degree")
    return a


def _load_support(
    solution,
    *,
    anomaly_observed,
    reference_observed,
    degree_transfer,
    k_prime,
    degree_zero,
    degree_one,
    reference_identity,
):
    """Audit recoverable degrees in an existing inverse-load solution.

    Parameters
    ----------
    solution : Harmonics or LoadCoefficientResponses
        Supplied inverse-load coefficients in numerical metres (Harmonics)
        or measured length units. Unavailable degrees must have zero
        placeholders, without signed source responses.
    anomaly_observed, reference_observed : array_like of bool
        Coverage before filtering and reference subtraction, already aligned
        by degree and physical convention, including any missing degrees.
        Each flag applies to the whole degree.
    degree_transfer, k_prime : array_like
        Actual applied dimensionless degree multipliers and nominal
        dimensionless load Love numbers, respectively. One finite real
        value per represented degree, including excluded degrees.
    degree_zero, degree_one : {'include', 'exclude'}
        Explicit low-degree policies. No replacement is inferred.
    reference_identity : str
        Provenance of the already subtracted reference.

    Returns
    -------
    _LoadSupport
        Original solution, reference identity, immutable degree mask and
        all applicable reason labels for each degree (empty if recoverable).
        Packed masks also exclude structurally inactive zonal sines.

    Notes
    -----
    This is algebraic support, not a numerical conditioning guarantee:
    nonzero transfer and non-singular Love factor are tested exactly.
    Observed zeros remain recoverable. Coincident exclusions and missing
    inputs retain distinct reasons; no unavailable values are substituted,
    and no inverse, filter or reference subtraction is repeated. Physical
    alignment and the nominal transfer convention are caller declarations.

    Examples
    --------
    >>> h = Harmonics([0, 0, 0, 0, 0, 0], [0]*6)
    >>> result = _load_support(
    ...     h, anomaly_observed=[True]*3, reference_observed=[True]*3,
    ...     degree_transfer=[1, 1, 0], k_prime=[0, 0, -1],
    ...     degree_zero="include", degree_one="exclude",
    ...     reference_identity="synthetic reference")
    >>> result.recoverable_degrees
    (True, False, False)
    >>> result.reasons[2]
    ('singular Love number', 'zero transfer')
    """
    _label(reference_identity)
    if degree_zero not in ("include", "exclude") or degree_one not in (
        "include",
        "exclude",
    ):
        raise ValueError("Explicit low-degree policies required")
    c, s, responses = _channels(solution)
    represented = solution if isinstance(solution, Harmonics) else Harmonics(c, s)
    degree = represented.degree
    observed = _flags(anomaly_observed, degree)
    reference = _flags(reference_observed, degree)
    transfer = _factors(degree_transfer, degree)
    love = _factors(k_prime, degree)
    reasons = tuple(
        tuple(
            label
            for label, condition in (
                ("missing anomaly degree", not observed[n]),
                ("missing reference degree", not reference[n]),
                (
                    "excluded low degree",
                    (n == 0 and degree_zero == "exclude")
                    or (n == 1 and degree_one == "exclude"),
                ),
                ("singular Love number", love[n] == -1),
                ("zero transfer", transfer[n] == 0),
            )
            if condition
        )
        for n in range(degree + 1)
    )
    flags = tuple(not why for why in reasons)
    result = _LoadSupport(solution, reference_identity, flags, reasons)
    cosine, sine = result.coefficient_masks()
    if np.any(c[~cosine] != 0) or np.any(s[~sine] != 0):
        raise ValueError("Unavailable coefficients require zero placeholders")
    if responses is not None:
        if not np.array_equal(flags, _flags(responses.observed_degrees, degree)):
            raise ValueError("Recoverable support disagrees with inverse solution")
        if any(
            matrix[~mask].count_nonzero()
            for q, mask in ((responses.cosine, cosine), (responses.sine, sine))
            for matrix in q.responses.values()
        ):
            raise ValueError("Unavailable coefficients carry signed responses")
    return result
