"""Contrasts on shared monthly map support with common signed sources."""

from collections.abc import Mapping, Set
from math import fsum
from typing import NamedTuple

import numpy as np
from thegeodesy import u

from ._basin_responses import _basin_responses, _BasinResponse


class _BasinContrast(NamedTuple):
    left: _BasinResponse
    right: _BasinResponse
    monthly: dict
    months: tuple
    sources: tuple
    responses: u.Quantity
    covariance: u.Quantity
    cross_covariance: u.Quantity


def _basin_contrast(
    rows,
    areas,
    left_fractions,
    right_fractions,
    *,
    cell_ids,
    minimum_coverage,
    unit,
    policy,
    source_names,
    modes,
):
    """Return left-minus-right averages and their shared-source covariance.

    Both basins use the same ordered physical cells, monthly fields, masks
    and signed response maps. Membership fractions and actual covered
    areas are separate; each mean uses its own represented area. A missing
    or inadequate mean on either side leaves the contrast absent. The
    full diagnostics and coverage of each side are retained. Named modes
    represent the same unit-standardised source on both sides; the cross
    covariance is left months by right months, restricted to paired months.
    """
    rows = tuple(rows)
    for labels in (cell_ids, source_names):
        if isinstance(labels, (str, bytes, Set, Mapping)) or np.ma.is_masked(labels):
            raise ValueError("Expected ordered physical and source labels")
    cells, names = tuple(cell_ids), tuple(source_names)
    unit = u.Unit(unit)
    kw = dict(
        cell_ids=cells,
        minimum_coverage=minimum_coverage,
        unit=unit,
        policy=policy,
        source_names=names,
        modes=modes,
    )
    left = _basin_responses(rows, areas, left_fractions, **kw)
    right = _basin_responses(rows, areas, right_fractions, **kw)
    lm = {month: i for i, month in enumerate(left.months)}
    rm = {month: i for i, month in enumerate(right.months)}
    months = tuple(month for month in left.months if month in rm)

    # The weights of each available mean sum to one. Remove a common
    # level before projection to avoid losing a small contrast between
    # two large values or shared responses. Centre only on active cells.
    def contrast(values, first, second):
        active = (first > 0) | (second > 0)
        x = np.asarray(values.m_as(unit), dtype=float)[active]
        anchor = np.clip(0.0, np.min(x), np.max(x))
        return fsum((first[active] - second[active]) * (x - anchor))

    inputs = {month: values for month, values, _ in rows}
    monthly = {}
    for month in left.monthly:
        a, b = left.monthly[month], right.monthly[month]
        monthly[month] = None
        if month in lm and month in rm:
            value = contrast(inputs[month], a[3], b[3]) * unit
            if not np.isfinite(value.m_as(unit)):
                raise ValueError("Unrepresentable basin contrast")
            monthly[month] = value
    L = left.responses.m_as(unit)[[lm[m] for m in months], :]
    R = right.responses.m_as(unit)[[rm[m] for m in months], :]
    with np.errstate(over="ignore", invalid="ignore"):
        difference = np.empty_like(L)
        for i, month in enumerate(months):
            for j, name in enumerate(names):
                difference[i, j] = contrast(
                    modes[month][name], left.monthly[month][3], right.monthly[month][3]
                )
        cov = difference @ difference.T
        cross = L @ R.T
    if not all(np.isfinite(x).all() for x in (difference, cov, cross)):
        raise ValueError("Unrepresentable contrast response or covariance")
    return _BasinContrast(
        left,
        right,
        monthly,
        months,
        left.sources,
        difference * unit,
        cov * unit**2,
        cross * unit**2,
    )
