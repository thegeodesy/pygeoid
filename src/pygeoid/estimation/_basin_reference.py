"""Compare spatial and temporal centring on explicit basin support."""

from collections.abc import Mapping, Set
from math import fsum
from typing import NamedTuple

import numpy as np
from thegeodesy import u

from ._basin_responses import _basin_responses


class _CentredBasin(NamedTuple):
    months: tuple
    values: u.Quantity
    responses: u.Quantity
    covariance: u.Quantity


def _centre(values, weights):
    """Subtract a mean without rounding a common large offset first."""
    active = weights > 0
    anchor = values[np.flatnonzero(active)[0]]
    shifted = values - anchor
    offset = np.array([fsum(weights[active] * column[active]) for column in shifted.T])
    return shifted - offset


def _basin_reference(
    rows,
    areas,
    fractions,
    *,
    cell_ids,
    minimum_coverage,
    unit,
    policy,
    source_names,
    modes,
    reference_weights,
):
    """Compare cell-before-basin and basin-before-time reference subtraction.

    Parameters
    ----------
    rows : iterable
        (month ID, cell quantity or None, Boolean missing mask or None),
        as in the existing basin response operation.
    areas, fractions, cell_ids, minimum_coverage, unit, policy
        Explicit physical geometry and support policy ('monthly' or
        'intersection'), as in the existing basin response operation.
    source_names, modes
        Ordered independent source labels and month-to-source cell responses.
        Repeated labels describe the same signed uncertainty source.
    reference_weights : mapping
        Nonnegative, dimensionless temporal weights keyed by every input
        month. Missing and inadequate months must have zero weight.
        Positive weights are normalised over valid months for basin
        centring, and independently over each observed cell for cellwise
        centring. No reference coverage is fabricated.

    Returns
    -------
    dict
        Raw basin results and area diagnostics, two centred basin results,
        their signed difference on common available months, and the
        actual reference weights. Cell-first results exclude a month if
        a positively weighted cell has no reference observations.
        Covariance uses the shared response basis, not independent errors
        for the two routes. Missing and zero-area months are not zeros.
    """
    rows = tuple(rows)
    if any(
        isinstance(x, (str, bytes, Mapping, Set)) or np.ma.is_masked(x)
        for x in (cell_ids, source_names)
    ):
        raise ValueError("Expected ordered labels")
    cells = tuple(cell_ids)
    names = tuple(source_names)
    raw = _basin_responses(
        rows,
        areas,
        fractions,
        cell_ids=cells,
        minimum_coverage=minimum_coverage,
        unit=unit,
        policy=policy,
        source_names=names,
        modes=modes,
    )
    if not isinstance(reference_weights, Mapping) or set(reference_weights) != set(
        raw.monthly
    ):
        raise ValueError("Explicit weight required for every month")
    w0 = tuple(reference_weights[k] for k in raw.monthly)
    if (
        any(
            np.ndim(x) or hasattr(x, "units") or np.asarray(x).dtype.kind not in "fiu"
            for x in w0
        )
        or np.ma.is_masked(w0)
        or np.asarray(w0).dtype.kind not in "fiu"
    ):
        raise ValueError("Invalid temporal weights")
    w = np.asarray(w0, dtype=float)
    if (
        not np.isfinite(w).all()
        or np.any(w < 0)
        or np.any((w == 0) & (np.asarray(w0) != 0))
    ):
        raise ValueError("Invalid temporal weights")
    valid = np.array([k in raw.months for k in raw.monthly])
    if np.any(w[~valid] != 0) or not np.any(w[valid] > 0):
        raise ValueError("Expected a supported positive reference weight")
    w = w[valid]
    # Scale first so even very large finite weights have a finite sum.
    positive = w > 0
    w = w / w.max()
    w = w / fsum(w)
    if np.any(positive & (w == 0)):
        raise ValueError("Unrepresentable normalised reference weights")
    spec = u.Unit(unit)

    def result(months, data):
        matrix = data[:, 1:]
        cov = matrix @ matrix.T
        if (
            not np.isfinite(data).all()
            or not np.isfinite(cov).all()
            or np.any((cov.diagonal() == 0) & np.any(matrix != 0, axis=1))
        ):
            raise ValueError("Unrepresentable centred response")
        return _CentredBasin(
            tuple(months), data[:, 0] * spec, matrix * spec, cov * spec**2
        )

    maps = {k: field for k, field, _ in rows}
    spatial = np.stack([raw.monthly[k][3] for k in raw.months])
    active = spatial > 0
    fields = np.full((len(raw.months), len(cells), len(names) + 1), np.nan)
    for i, k in enumerate(raw.months):
        fields[i] = np.column_stack(
            [maps[k].m_as(spec), *(modes[k][source].m_as(spec) for source in names)]
        )
    cell_weights = np.zeros(active.shape)
    centred = np.full_like(fields, np.nan)
    for j in range(len(cells)):
        keep = active[:, j]
        weighted = w[keep]
        if not np.any(weighted > 0):
            continue
        weighted = weighted / fsum(weighted)
        cell_weights[keep, j] = weighted
        centred[keep, j] = _centre(fields[keep, j], weighted)
        if not np.isfinite(centred[keep, j]).all():
            raise ValueError("Unrepresentable cell centring")
    available = np.all(~active | np.isfinite(centred).all(axis=2), axis=1)
    projected = np.array(
        [
            [fsum(spatial[i, active[i]] * column[active[i]]) for column in centred[i].T]
            for i in np.flatnonzero(available)
        ]
    ).reshape(-1, len(names) + 1)
    if np.all(spatial == spatial[0]):
        # With a common spatial operator, centring commutes with projection.
        # Centre at each cell to preserve small changes on large baselines.
        basin = projected
    else:
        basin_values = np.array([raw.monthly[k][0].m_as(spec) for k in raw.months])
        basin = _centre(np.column_stack((basin_values, raw.responses.m_as(spec))), w)
    common = tuple(k for k, ok in zip(raw.months, available, strict=True) if ok)
    return dict(
        raw=raw,
        basin_first=result(raw.months, basin),
        cell_first=result(common, projected),
        difference=result(common, projected - basin[available]),
        cell_reference_weights=cell_weights,
        basin_reference_weights=w,
        cell_reference_missing=tuple(
            k for k, ok in zip(raw.months, available, strict=True) if not ok
        ),
    )
