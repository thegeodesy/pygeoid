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
