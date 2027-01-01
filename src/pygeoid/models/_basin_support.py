"""Explicit common or changing basin support, retaining the original area."""

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in

from ._basin_mean import _basin_mean, _monthly_basin


def _basin_support(rows, areas, fractions, *, cell_ids, minimum_coverage, unit, policy):
    """Return monthly results and missing/excluded support diagnostics."""
    rows = tuple(rows)
    if policy not in ("intersection", "monthly"):
        raise ValueError("Explicit support policy required")
    masks = []
    for _, v, m in rows:
        if v is None:
            if m is not None:
                raise ValueError("Missing month has no mask")
        else:
            if (
                np.ma.is_masked(m)
                or np.asarray(m).dtype != bool
                or np.shape(m) != np.shape(areas)
            ):
                raise ValueError("Invalid monthly support mask")
            masks.append(m)
    common = np.logical_or.reduce(masks, axis=0) if masks else None
    actual = tuple(
        (k, v, None if v is None else (common if policy == "intersection" else m))
        for k, v, m in rows
    )
    if not masks:
        # No observed month reached the ordinary area validation.
        _basin_mean(
            np.zeros(np.shape(areas)) * unit,
            areas,
            fractions,
            np.ones(np.shape(areas), dtype=bool),
            cell_ids=cell_ids,
            minimum_coverage=minimum_coverage,
            retain_invalid=True,
        )
    result = _monthly_basin(
        actual,
        areas,
        fractions,
        cell_ids=cell_ids,
        minimum_coverage=minimum_coverage,
        unit=unit,
    )
    weights = np.asarray(magnitude_in(areas, u.m**2), dtype=float) * np.asarray(
        fractions, dtype=float
    )
    total = weights.sum() * u.m**2
    masks_by_id = {k: m for k, _, m in actual}
    diagnosis = {
        k: ("missing month", total)
        if r is None
        else (
            "insufficient coverage" if r[0] is None else None,
            weights[np.asarray(masks_by_id[k])].sum() * u.m**2,
        )
        for k, r in result.items()
    }
    return result, diagnosis


def _nested_basin(
    rows,
    fine_areas,
    fractions,
    *,
    cell_ids,
    parent_ids,
    parent_areas,
    parent_for_cell,
    minimum_coverage,
    unit,
    policy,
):
    """Compare a fine basin history and its explicit parent-cell aggregation.

    Each unique child belongs to exactly one supplied parent. Child areas
    must exhaust its declared area; overlap fractions are supplied, not
    inferred. Parent means are weighted by the represented basin area,
    not by whole parent area. Missing child area remains missing even
    when some children in the same parent are represented.
    """
    from collections.abc import Mapping, Set
    from math import fsum

    for labels in (cell_ids, parent_ids):
        if isinstance(labels, (str, bytes, Set, Mapping)) or np.ma.is_masked(labels):
            raise ValueError("Expected ordered physical cell identities")
    cells, parents = tuple(cell_ids), tuple(parent_ids)
    rows = tuple(rows)
    fine, diagnosis = _basin_support(
        rows,
        fine_areas,
        fractions,
        cell_ids=cells,
        minimum_coverage=minimum_coverage,
        unit=unit,
        policy=policy,
    )
    # Reuse physical-cell and area validation for the coarse geometry.
    _basin_mean(
        np.zeros(len(parents)) * unit,
        parent_areas,
        np.ones(len(parents)),
        np.zeros(len(parents), dtype=bool),
        cell_ids=parents,
        minimum_coverage=0,
    )
    a = np.asarray(magnitude_in(fine_areas, u.m**2), dtype=float)
    p = np.asarray(magnitude_in(parent_areas, u.m**2), dtype=float)
    if (
        np.any(p <= 0)
        or not isinstance(parent_for_cell, Mapping)
        or set(parent_for_cell) != set(cells)
        or set(parent_for_cell.values()) != set(parents)
    ):
        raise ValueError("Incompatible child-to-parent mapping")
    grouped = {key: [] for key in parents}
    for i, key in enumerate(cells):
        grouped[parent_for_cell[key]].append(i)
    groups = [np.array(grouped[key], dtype=int) for key in parents]
    summed = np.array([fsum(a[i]) for i in groups])
    # Reject incomplete or overfilled parent geometry, allowing binary64
    # conversion and summation error only (no geographic area tolerance).
    if not np.allclose(summed, p, rtol=8 * np.finfo(float).eps, atol=0):
        raise ValueError("Child areas do not exhaust parent areas")
    basin = a * np.asarray(fractions, dtype=float)
    total = np.array([fsum(basin[i]) for i in groups])
    parent_fractions = np.minimum(total / summed, 1)
    masks = [m for _, v, m in rows if v is not None]
    common = np.logical_or.reduce(masks, axis=0) if masks else None
    parent_history, represented, missing, parent_values = {}, {}, {}, {}
    for month, values, mask in rows:
        if values is None:
            parent_history[month] = None
            represented[month] = np.zeros_like(total) * u.m**2
            missing[month] = total * u.m**2
            parent_values[month] = None
            continue
        mask = np.asarray(common if policy == "intersection" else mask)
        active = (~mask) & (basin > 0)
        x = np.asarray(values.to(unit).magnitude, dtype=float)
        available = np.array([fsum(basin[i][active[i]]) for i in groups])
        excluded = np.array([fsum(basin[i][mask[i]]) for i in groups])
        represented[month], missing[month] = available * u.m**2, excluded * u.m**2
        y = np.full(len(parents), np.nan)
        for j, i in enumerate(groups):
            if available[j] > 0:
                chosen = i[active[i]]
                y[j] = fsum((basin[chosen] / available[j]) * x[chosen])
        parent_values[month] = y * unit
        # Denominator for coverage is the original basin, not only valid
        # child area. Reuse the already evaluated fine threshold and coverage.
        _, coverage, effective, _ = fine[month]
        if fine[month][0] is None:
            parent_history[month] = None, coverage, effective, np.zeros(len(parents))
        else:
            mean, _, _, w = _basin_mean(
                y * unit,
                available * u.m**2,
                np.ones(len(parents)),
                available == 0,
                cell_ids=parents,
                minimum_coverage=0,
            )
            parent_history[month] = mean, coverage, effective, w
    return dict(
        parent_ids=parents,
        parent_areas=summed * u.m**2,
        parent_fractions=parent_fractions,
        fine=fine,
        parent=parent_history,
        diagnosis=diagnosis,
        represented=represented,
        missing=missing,
        parent_values=parent_values,
    )
