"""Area accounting on fixed reference and changing monthly basin support."""

from typing import NamedTuple

import numpy as np
from thegeodesy import u

from ._basin_mean import _basin_mean


class _Coverage(NamedTuple):
    status: str
    denominator: u.Quantity
    represented: u.Quantity
    omitted: u.Quantity
    fraction: float
    weights: np.ndarray | None


class _BasinCoverage(NamedTuple):
    total: u.Quantity
    baseline: u.Quantity
    baseline_excluded: u.Quantity
    rows: tuple


def _basin_coverage(rows, areas, fractions, *, cell_ids, baseline_missing):
    """Track fixed-baseline and monthly support from supplied cell areas.

    Parameters
    ----------
    rows : iterable
        Ordered (month ID, boolean missing mask or None for a gap) pairs.
    areas : Quantity
        Area of each unique physical cell (square metres after conversion).
    fractions : array_like
        Fraction of each cell intersecting the basin, in [0, 1].
    cell_ids : sequence
        Ordered unique physical cell identities; count a wrapped seam once.
    baseline_missing : array_like of bool
        Cells excluded from the declared fixed reference domain.

    Returns
    -------
    _BasinCoverage
        Original intersected basin area, fixed baseline area, area outside
        baseline, and rows (month, fixed, variable). Each coverage reports
        its denominator, represented and omitted area, fraction and weights.
        Fixed coverage uses the baseline area; variable coverage uses the
        full basin area. Their fractions are therefore not interchangeable.
        Normalised monthly weights use represented area; fixed weights
        require complete baseline coverage (otherwise None). No missing
        area is treated as a zero field. A gap is explicitly distinguished
        from an observed month with zero coverage.

    Notes
    -----
    The caller supplies validated intersections and geometry in a common
    frame, radius and area convention. No polygon clipping, duplicate seam
    detection from coordinates, redistribution or interpolation is performed.
    """
    if isinstance(cell_ids, (str, bytes, set, frozenset, dict)) or np.ma.is_masked(
        cell_ids
    ):
        raise ValueError("Require ordered physical cell IDs")
    ids = tuple(cell_ids)
    shape = (len(ids),)

    def mask_array(mask):
        a = np.asarray(mask)
        if np.ma.is_masked(mask) or a.shape != shape or a.dtype != bool:
            raise ValueError("Explicit missing mask required")
        return a

    baseline_missing = mask_array(baseline_missing)
    values = np.ones(shape) * u.dimensionless

    def area_summary(mask, f):
        return _basin_mean(
            values,
            areas,
            f,
            mask,
            cell_ids=ids,
            minimum_coverage=0,
            retain_invalid=True,
        )

    # Existing area/identity/fraction validation also runs with no months.
    _, _, total, _ = area_summary(np.zeros(shape, bool), fractions)
    _, _, baseline, _ = area_summary(baseline_missing, fractions)
    _, _, outside, _ = area_summary(~baseline_missing, fractions)
    # The baseline omits no positive-area cells outside its explicit domain.
    # Keep omitted area by an independent sum, not subtraction of nearly
    # equal large areas.
    fixed_fractions = np.asarray(fractions, dtype=float).copy()
    fixed_fractions[baseline_missing] = 0
    if baseline.m_as(u.m**2) == 0:
        raise ValueError("Zero baseline area")

    def measure(mask, f, domain, *, fixed, gap):
        result, fraction, represented, weights = area_summary(mask, f)
        _, _, omitted, _ = area_summary(~mask, f)
        if gap:
            status = "missing month"
        elif result is None:
            status = "zero coverage"
        elif fixed and omitted.m_as(u.m**2) > 0:
            status = "incomplete baseline"
        else:
            status = "available"
        if status != "available":
            weights = None
        return _Coverage(status, domain, represented, omitted, fraction, weights)

    rows = tuple(rows)
    seen = set()
    output = []
    for key, mask in rows:
        if key is None or (isinstance(key, str) and not key.strip()) or key in seen:
            raise ValueError("Expected unique month identities")
        seen.add(key)
        gap = mask is None
        missing = np.ones(shape, bool) if gap else mask_array(mask)
        fixed = measure(missing, fixed_fractions, baseline, fixed=True, gap=gap)
        variable = measure(missing, fractions, total, fixed=False, gap=gap)
        output.append((key, fixed, variable))
    return _BasinCoverage(total, baseline, outside, tuple(output))
