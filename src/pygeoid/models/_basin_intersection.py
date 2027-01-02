"""Area accounting for two basins on supplied joint fractional support."""

from collections.abc import Mapping, Set
from dataclasses import dataclass
from math import fsum

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in

from ._basin_fractions import _real
from ._basin_mean import _basin_mean
from ._operator_support import _mask


@dataclass(frozen=True, slots=True, eq=False)
class _BasinIntersection:
    """Common represented area and separate marginal basin denominators.

    Attributes
    ----------
    cell_ids : tuple
        Original ordered unique physical cell identities.
    areas : pint.Quantity
        Original physical cell areas converted to square metres.
    fractions : tuple
        Immutable left, right and supplied joint intersection fractions.
    left_missing, right_missing : tuple of bool
        Original individual cell masks.
    common_missing : tuple of bool
        Union of the two missing-cell masks.
    left_total, right_total, joint_total : pint.Quantity
        Original geometric basin and joint overlap areas (m²).
    common_represented : pint.Quantity
        Joint area represented by both samples (m²).
    left_represented, right_represented : pint.Quantity
        Individual represented areas under each operand's own mask (m²).
    left_coverage, right_coverage : float or None
        The common represented area divided by each respective original
        basin area. A zero denominator gives None, not zero coverage.
    left_individual_coverage, right_individual_coverage, joint_coverage
        The corresponding individual fractions and common-to-joint ratio.
    """

    cell_ids: tuple
    areas: u.Quantity
    fractions: tuple
    left_missing: tuple[bool, ...]
    right_missing: tuple[bool, ...]
    common_missing: tuple[bool, ...]
    left_total: u.Quantity
    right_total: u.Quantity
    joint_total: u.Quantity
    common_represented: u.Quantity
    left_represented: u.Quantity
    right_represented: u.Quantity
    left_coverage: float | None
    right_coverage: float | None
    left_individual_coverage: float | None
    right_individual_coverage: float | None
    joint_coverage: float | None


def _basin_intersection(
    areas,
    left_fractions,
    right_fractions,
    joint_fractions,
    *,
    cell_ids,
    left_missing,
    right_missing,
):
    r"""Account for a supplied intersection of two registered basin supports.

    Parameters
    ----------
    areas : pint.Quantity
        One nonnegative area in square metres or equivalent per unique
        physical cell, in the common declared geometry.
    left_fractions, right_fractions, joint_fractions : array_like
        Dimensionless real fractions in [0, 1], in original cell order.
        The third vector is the explicitly supplied intersection fraction
        of each whole cell. It must satisfy the bounds
        max(0, left + right - 1) <= joint <= min(left, right) in every cell.
        The lower bound uses a compensated binary64 sum; no geographic
        tolerance, clipping or inference of joint fractions is performed.
    cell_ids : sequence
        Ordered distinct physical cell identities (a wrapped seam counted
        once), not separately sampled coordinates or row positions.
    left_missing, right_missing : array_like of bool
        Explicit unavailable cells in the two samples, independently.
        True excludes a cell; a zero fraction is a known geometric zero.

    Returns
    -------
    _BasinIntersection
        Geometric areas, represented common and individual areas, and
        coverage fractions with each original basin denominator retained.

    Notes
    -----
    For cell area A and supplied joint fraction f, the common represented
    contribution is A*f only where neither sample is missing. The two
    common coverage fractions generally differ because their original
    geometric denominators differ. Individual represented fractions are
    separate diagnostics. No polygon clipping, independence of fractions,
    minimum-fraction intersection estimate, interpolation or redistribution
    is inferred. The caller declares a shared registered body/frame and area
    convention; no field values, height or epoch transformation are used.

    Examples
    --------
    >>> result = _basin_intersection(
    ...     [4, 8]*u.m**2, [.75, .5], [.5, .25], [.25, .125],
    ...     cell_ids=("a", "b"), left_missing=[False, False],
    ...     right_missing=[False, True])
    >>> float(result.common_represented.m_as(u.m**2))
    1.0
    >>> result.left_coverage, result.right_coverage
    (0.14285714285714285, 0.25)
    """
    if isinstance(cell_ids, (str, bytes, Mapping, Set)) or np.ma.isMaskedArray(
        cell_ids
    ):
        raise ValueError("Expected ordered physical cell identities")
    ids = tuple(cell_ids)
    n = len(ids)
    # Reuse the existing area and unique physical identity validation on
    # the full registration even for a geometrically empty basin.
    _basin_mean(
        np.ones(n) * u.dimensionless,
        areas,
        np.ones(n),
        np.zeros(n, bool),
        cell_ids=ids,
        minimum_coverage=0,
    )
    a = _real(magnitude_in(areas, u.m**2))

    def fractions(value):
        if hasattr(value, "units"):
            raise ValueError("Expected numerical basin fractions")
        f = _real(value)
        if f.shape != (n,) or np.any((f < 0) | (f > 1)):
            raise ValueError("Expected one fraction in [0, 1] per physical cell")
        return f

    left, right, joint = map(
        fractions, (left_fractions, right_fractions, joint_fractions)
    )
    lower = np.array(
        [max(0.0, fsum((x, y, -1.0))) for x, y in zip(left, right, strict=True)]
    )
    if np.any(joint < lower) or np.any(joint > np.minimum(left, right)):
        raise ValueError("Joint intersection fraction violates marginal bounds")
    lm, rm = (_mask(v, n) for v in (left_missing, right_missing))
    missing = lm | rm

    def account(f, mask):
        weights = a * f
        if not np.isfinite(weights).all() or np.any((a > 0) & (f > 0) & (weights == 0)):
            raise ValueError("Unrepresentable positive basin area")
        return fsum(weights), fsum(weights[~mask])

    lt, lr = account(left, lm)
    rt, rr = account(right, rm)
    jt, common = account(joint, missing)

    def ratio(part, total):
        return part / total if total else None

    return _BasinIntersection(
        ids,
        a.copy() * u.m**2,
        tuple(tuple(map(float, f)) for f in (left, right, joint)),
        tuple(map(bool, lm)),
        tuple(map(bool, rm)),
        tuple(map(bool, missing)),
        lt * u.m**2,
        rt * u.m**2,
        jt * u.m**2,
        common * u.m**2,
        lr * u.m**2,
        rr * u.m**2,
        ratio(common, lt),
        ratio(common, rt),
        ratio(lr, lt),
        ratio(rr, rt),
        ratio(common, jt),
    )
