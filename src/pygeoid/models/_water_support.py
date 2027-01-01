"""Declared low-degree support of existing equivalent-water coefficients."""

from collections.abc import Mapping, Set
from typing import NamedTuple

import numpy as np
from thegeodesy import earth, u
from thegeodesy.metrology import Quantity
from thegeodesy.numerics import Harmonics

from ._low_degree import _valid_month
from ._model import _label


class _WaterSupportRow(NamedTuple):
    month: str | tuple[int, int]
    solution: object | None
    observed_degrees: tuple[bool, ...] | None
    missing_degrees: tuple[int, ...] | None
    replacement: tuple | None

    def nominal_metres(self):
        """Display existing nominal coefficients; unavailable slots are NaN."""
        if self.solution is None:
            return None
        c, s, _ = _channels(self.solution)
        observed = np.asarray(self.observed_degrees)
        active = np.repeat(observed, np.arange(len(observed)) + 1)
        return np.where(active, c, np.nan) * u.m, np.where(active, s, np.nan) * u.m


class _WaterSupport(NamedTuple):
    rows: tuple[_WaterSupportRow, ...]
    degree: int
    reference_identity: str
    frame: str
    body: str
    normalisation: str
    degree_zero: str
    degree_zero_reason: str
    degree_one: str
    excluded_degrees: tuple[int, ...]
    common_observed_degrees: tuple[bool, ...] | None


def _channels(solution):
    if isinstance(solution, Harmonics):
        return solution.cosine, solution.sine, None
    response_type = getattr(earth, "LoadCoefficientResponses", None)
    if response_type is not None and isinstance(solution, response_type):
        if not isinstance(solution.cosine, Quantity) or not isinstance(
            solution.sine, Quantity
        ):
            raise TypeError("Expected measured inverse-load coefficients")
        return (
            solution.cosine.nominal.m_as(u.m),
            solution.sine.nominal.m_as(u.m),
            solution,
        )
    raise TypeError("Expected existing equivalent-water Harmonics or load responses")


def _flags(flags, degree):
    if (
        hasattr(flags, "units")
        or np.ma.isMaskedArray(flags)
        or np.asarray(flags).dtype != bool
        or np.shape(flags) != (degree + 1,)
    ):
        raise ValueError("Expected one explicit observed-degree Boolean per degree")
    return np.asarray(flags).copy()


def _replacement(value, c, s):
    """Match a declared degree-one replacement to the existing metre solution."""
    if not isinstance(value, (tuple, list)) or len(value) != 3:
        raise ValueError("Require degree-one replacement provenance and values")
    label, cosine, sine = value
    _label(label)
    for declared, existing in ((cosine, c[1:3]), (sine, s[1:3])):
        if (
            not isinstance(declared, u.Quantity)
            or np.ma.isMaskedArray(declared.magnitude)
            or np.asarray(declared.magnitude).dtype.kind not in "fiu"
            or not np.array_equal(declared.m_as(u.m), existing)
        ):
            raise ValueError("Replacement disagrees with existing degree-one values")
    return label, tuple(float(v) for v in c[1:3]), tuple(float(v) for v in s[1:3])


def _water_support(
    rows,
    *,
    degree,
    reference_identity,
    frame,
    body,
    normalisation,
    degree_zero,
    degree_zero_reason,
    degree_one,
):
    """Retain existing equivalent-water solutions and explicit degree support.

    Parameters
    ----------
    rows : iterable
        Ordered (month, reference identity, solution, observed flags,
        degree-one replacement) declarations. A gap has None in all four
        fields after month. A solution is already-computed Harmonics in
        numerical metres (as returned by the existing water-height inverse)
        or the released LoadCoefficientResponses in length units. The latter
        retains signed source responses and must agree with supplied flags.
        The replacement, when required, is (source identifier, C10/C11,
        S10/S11) with explicit length units and exact existing values.
    degree : int
        Declared common maximum degree, including any trailing missing degree.
    reference_identity, frame, body : str
        Explicit common reference identity and load convention evidence.
        No frame or geocentre transformation is inferred.
    normalisation : {'4pi'}
        Matching real fully normalised phase-free convention.
    degree_zero : {'include', 'exclude'}
        Include requires observed degree zero (an observed zero is valid).
        Exclusion requires an unobserved zero placeholder.
    degree_zero_reason : str
        Caller-supplied evidence/reason for the mass/degree-zero handling.
    degree_one : {'replace', 'exclude'}
        Require explicit already-applied replacement on every live solution,
        or excluded/unobserved zero placeholders. No default geocentre.

    Returns
    -------
    _WaterSupport
        Original solutions and masks in source month order, gap rows,
        explicit excluded/missing degrees and replacement provenance, and
        intersection of observed degrees over live months (None if none).
        Each live row can render nominal metres with NaN at unavailable
        coefficients. No inverse load, spatial synthesis, reference
        subtraction, gap filling or replacement is performed here.

    Notes
    -----
    Observed flag is evidence, not a test of numeric magnitude. Zero
    placeholders for missing/excluded degrees are required by the finite
    coefficient objects and have no signed response rows. They are never
    reported as observations. The inactive zonal sine remains a structural
    zero. Caller metadata documents shared load conventions; already
    computed metre coefficients cannot verify the original Love numbers,
    mass/density/radius assumptions or replacement accuracy.

    Examples
    --------
    >>> h = Harmonics([0, 0, 0, 0, 0, 0], [0]*6)
    >>> r = _water_support(
    ...     [("a", "ref", h, [False, False, True], None)], degree=2,
    ...     reference_identity="ref", frame="CE", body="Earth",
    ...     normalisation="4pi", degree_zero="exclude",
    ...     degree_zero_reason="mass excluded", degree_one="exclude")
    >>> r.common_observed_degrees
    (False, False, True)
    >>> r.rows[0].nominal_metres()[0].magnitude.tolist()[3:]
    [0.0, 0.0, 0.0]
    """
    for label in (reference_identity, frame, body, degree_zero_reason):
        _label(label)
    if (
        type(degree) is not int
        or not 0 <= degree <= 2190
        or normalisation != "4pi"
        or degree_zero not in ("include", "exclude")
        or degree_one not in ("replace", "exclude")
        or (degree == 0 and degree_one == "replace")
        or isinstance(rows, (str, bytes, Mapping, Set))
    ):
        raise ValueError("Require an explicit compatible load support policy")
    excluded = tuple(
        n
        for n, policy in ((0, degree_zero), (1, degree_one))
        if n <= degree and policy == "exclude"
    )
    ordered, seen, common = [], set(), None
    for month, ref, solution, observed, replacement in rows:
        if not _valid_month(month):
            _label(month)
        if month in seen:
            raise ValueError("Duplicate month")
        seen.add(month)
        if solution is None:
            if any(v is not None for v in (ref, observed, replacement)):
                raise ValueError("Gap month cannot declare a solution or support")
            ordered.append(_WaterSupportRow(month, None, None, None, None))
            continue
        if ref != reference_identity:
            raise ValueError("Inconsistent load reference identity")
        c, s, responses = _channels(solution)
        flags = _flags(observed, degree)
        # Harmonics checks triangular shape, finiteness and inactive S(n,0).
        represented = solution if isinstance(solution, Harmonics) else Harmonics(c, s)
        if represented.degree != degree:
            raise ValueError("Inconsistent packed water coefficient support")
        if responses is not None and not np.array_equal(
            flags, _flags(responses.observed_degrees, degree)
        ):
            raise ValueError("Observed-degrees declaration disagrees with solution")
        if any(flags[n] for n in excluded) or (
            degree_zero == "include" and not flags[0]
        ):
            raise ValueError("Inconsistent degree-zero or exclusion support")
        active = np.repeat(flags, np.arange(degree + 1) + 1)
        if np.any(c[~active] != 0) or np.any(s[~active] != 0):
            raise ValueError("Missing/excluded coefficients require zero placeholders")
        if responses is not None:
            zonal = np.arange(degree + 1) * np.arange(1, degree + 2) // 2
            inactive_sine = ~active
            inactive_sine[zonal] = True
            if any(
                matrix[blocked].count_nonzero()
                for q, blocked in (
                    (responses.cosine, ~active),
                    (responses.sine, inactive_sine),
                )
                for matrix in q.responses.values()
            ):
                raise ValueError("Unavailable or inactive coefficients carry responses")
        if degree_one == "replace":
            if not flags[1]:
                raise ValueError("Degree-one replacement must be represented")
            replacement = _replacement(replacement, c, s)
        elif replacement is not None:
            raise ValueError("No replacement allowed under degree-one exclusion")
        missing = tuple(
            n for n in range(degree + 1) if not flags[n] and n not in excluded
        )
        ordered.append(
            _WaterSupportRow(
                month, solution, tuple(map(bool, flags)), missing, replacement
            )
        )
        common = flags.copy() if common is None else common & flags
    return _WaterSupport(
        tuple(ordered),
        degree,
        reference_identity,
        frame,
        body,
        normalisation,
        degree_zero,
        degree_zero_reason,
        degree_one,
        excluded,
        None if common is None else tuple(map(bool, common)),
    )
