"""Sample each dated map independently on the same labelled locations."""

from typing import NamedTuple

import numpy as np
from thegeodesy import u

from ._gravity import _ids
from ._harmonic_heights import _harmonic_heights
from ._low_degree import _valid_month
from ._topographic_samples import _topographic_samples


def _monthly_points(
    rows,
    *,
    latitudes,
    longitudes,
    latitude,
    longitude,
    ids,
    registration,
    periodic,
    unit,
):
    """Sample nodal monthly height maps, keeping gaps and missing corners."""
    ids = _ids(ids)
    if latitude.shape != (len(ids),) or longitude.shape != (len(ids),):
        raise ValueError("Invalid target identities")
    seen = set()
    for month, values, missing in rows:
        if month in seen:
            raise ValueError("Duplicate month")
        seen.add(month)
        if values is None:
            if missing is not None:
                raise ValueError("Gap month cannot have a raster mask")
            yield month, ids, None, None
        else:
            val, mask = _topographic_samples(
                latitudes,
                longitudes,
                values,
                latitude,
                longitude,
                registration=registration,
                periodic=periodic,
                missing=missing,
            )
            yield month, ids, val.to(unit), mask


class _MonthlyComparison(NamedTuple):
    month: str | tuple[int, int]
    ids: tuple[str, ...]
    direct: u.Quantity | None
    direct_mask: np.ndarray | None
    interpolated: u.Quantity | None
    interpolated_mask: np.ndarray | None
    residual: u.Quantity | None
    residual_mask: np.ndarray | None


def _compare_monthly_points(
    rows,
    *,
    latitudes,
    longitudes,
    latitude,
    longitude,
    ids,
    registration,
    periodic,
    coefficient_unit,
    unit,
    block_size,
):
    """Compare direct angular height harmonics with registered monthly maps.

    Month labels are strings or (year, month) pairs.
    Each row is (month, height coefficients, direct missing mask, map,
    map missing mask), with None for an absent field and its mask. The
    coefficients already represent the same height functional as the
    supplied map, in explicit coefficient units. No gravity-to-height
    conversion or fill is inferred. Residual is interpolated minus
    direct, with the union of both missing masks when both fields exist.
    """
    ids = _ids(ids)
    if latitude.shape != (len(ids),) or longitude.shape != (len(ids),):
        raise ValueError("Invalid target identities")
    if (
        not isinstance(coefficient_unit, u.Unit)
        or not isinstance(unit, u.Unit)
        or registration != "node"
        or type(periodic) is not bool
        or type(block_size) is not int
        or block_size <= 0
    ):
        raise ValueError("Invalid comparison declaration")
    # Check declared length units even when all months are gaps.
    (1 * coefficient_unit).m_as(u.m)
    (1 * unit).m_as(u.m)
    seen = set()
    for month, coefficients, direct_missing, values, missing in rows:
        if not (_valid_month(month) or isinstance(month, str) and month.strip()):
            raise ValueError("Expected a month label")
        if month in seen:
            raise ValueError("Duplicate month")
        seen.add(month)
        direct = direct_mask = residual = residual_mask = None
        if coefficients is None:
            if direct_missing is not None:
                raise ValueError("Gap month cannot have a harmonic mask")
        else:
            _, direct, direct_mask = _harmonic_heights(
                coefficients,
                latitude,
                longitude,
                unit=coefficient_unit,
                ids=ids,
                missing=direct_missing,
                block_size=block_size,
            )
            direct = direct.to(unit)
        ((_, _, interpolated, interpolated_mask),) = _monthly_points(
            [(month, values, missing)],
            latitudes=latitudes,
            longitudes=longitudes,
            latitude=latitude,
            longitude=longitude,
            ids=ids,
            registration=registration,
            periodic=periodic,
            unit=unit,
        )
        if direct is not None and interpolated is not None:
            residual_mask = direct_mask | interpolated_mask
            diff = interpolated.m_as(unit) - direct.m_as(unit)
            if not np.isfinite(diff[~residual_mask]).all():
                raise ValueError("Unrepresentable interpolation residual")
            residual = np.where(residual_mask, np.nan, diff) * unit
        yield _MonthlyComparison(
            month,
            ids,
            direct,
            direct_mask,
            interpolated,
            interpolated_mask,
            residual,
            residual_mask,
        )
