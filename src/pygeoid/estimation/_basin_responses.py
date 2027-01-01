"""Project signed map responses onto the actual monthly basin support."""

from collections.abc import Mapping, Set
from math import fsum
from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in

from pygeoid.models._basin_support import _basin_support


class _BasinResponse(NamedTuple):
    monthly: dict
    diagnosis: dict
    months: tuple
    sources: tuple
    responses: u.Quantity
    covariance: u.Quantity


def _basin_responses(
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
):
    """Return monthly basin results, signed responses and basin covariance.

    Each observed month has one mapping of explicit source names to
    cell-aligned response quantities. Responses already include source
    standard uncertainties; different named modes are independent, and
    repeated names identify the same source across months. An absent
    effect must be declared by a zero response, not an absent source.
    Missing and inadequate months remain in diagnostics but not covariance.
    """
    if isinstance(source_names, (str, bytes, Set, Mapping)) or np.ma.is_masked(
        source_names
    ):
        raise ValueError("Expected ordered source labels")
    names = tuple(source_names)
    if any(not isinstance(x, str) or not x.strip() for x in names) or len(
        set(names)
    ) != len(names):
        raise ValueError("Invalid source labels")
    rows = tuple(rows)
    monthly, diagnosis = _basin_support(
        rows,
        areas,
        fractions,
        cell_ids=cell_ids,
        minimum_coverage=minimum_coverage,
        unit=unit,
        policy=policy,
    )
    observed = {k for k, value in monthly.items() if value is not None}
    if not isinstance(modes, Mapping) or set(modes) != observed:
        raise ValueError("Require responses for every observed month only")
    valid, response = [], []
    for month, result in monthly.items():
        if result is None:
            continue
        fields = modes[month]
        if not isinstance(fields, Mapping) or set(fields) != set(names):
            raise ValueError("Missing or unknown response source")
        if result[0] is None:
            continue
        weights = result[3]
        active = weights > 0
        projected = []
        for name in names:
            raw = magnitude_in(fields[name], unit)
            x = np.asarray(raw)
            if (
                np.ma.is_masked(raw)
                or x.dtype.kind not in "fiu"
                or x.shape != weights.shape
                or not np.isfinite(x[active]).all()
            ):
                raise ValueError("Invalid map response support")
            projected.append(fsum(weights[active] * x[active]))
        valid.append(month)
        response.append(projected)
    matrix = np.asarray(response, dtype=float).reshape(len(valid), len(names))
    with np.errstate(over="ignore", invalid="ignore"):
        covariance = matrix @ matrix.T
    if not np.isfinite(covariance).all():
        raise ValueError("Unrepresentable basin covariance")
    unit = u.Unit(unit)
    return _BasinResponse(
        monthly, diagnosis, tuple(valid), names, matrix * unit, covariance * unit**2
    )
