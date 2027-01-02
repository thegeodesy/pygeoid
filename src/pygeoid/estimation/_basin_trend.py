"""Dated trend adjustment of previously averaged, fixed-support basins."""

from collections.abc import Mapping
from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in

from pygeoid.models._gravity import _ids
from pygeoid.models._model import _label

from ._interval_covariance import _ordered
from ._monthly_trends import _monthly_trends


class _BasinTrend(NamedTuple):
    basin: str
    cell_ids: tuple[str, ...]
    months: tuple
    epochs: tuple
    windows: tuple
    reference: object
    values: u.Quantity
    valid: np.ndarray
    temporal_weights: np.ndarray
    spatial_weights: np.ndarray | None
    coverage: tuple
    effective_areas: tuple
    dated: tuple | None
    reason: str | None


def _basin_trend(
    monthly, *, basin, cell_ids, months, epochs, windows, reference, weights, unit
):
    """Fit a dated trend and annual cycle to fixed-support basin means.

    Parameters
    ----------
    monthly : mapping
        Existing monthly basin results keyed by every declared month:
        (mean quantity or None, coverage fraction, effective area,
        normalised cell weights), or None for a gap. The cell weights
        are in the same physical cell order for all months.
    basin, cell_ids : str, sequence of str
        Explicit basin identity and ordered unique physical cell IDs.
    months, epochs, windows, reference
        Dated trend declarations: (year, month) labels, naive civil
        timestamps, half-open observing windows and common origin.
        Missing months still have declared intended epochs and windows.
    weights : array_like
        Inverse variances in squared observation magnitude units, positive
        for available means and exactly zero for missing means.
    unit : Unit
        Common observation unit of the means and fit.

    Returns
    -------
    _BasinTrend
        Original month order, nominal values with NaN at gaps, temporal
        support and weights, common spatial weights (None if no
        available mean), coverage and effective area diagnostics, and
        existing dated fit or reason for insufficient support/rank.

    Notes
    -----
    A linear adjustment commutes with fixed spatial averaging when
    all cells share the same retained epochs, design and temporal
    weights. Equal coverage fractions alone do not establish fixed
    support: the actual normalised cell weights and effective area
    must match. No reaveraging, imputation, covariance inference or
    fitting on shifting spatial support is performed. Rate is per
    365.25 civil days, as in the existing dated estimator.

    Examples
    --------
    >>> from datetime import datetime, timedelta
    >>> t = datetime(2020, 1, 1)
    >>> month = (2020, 1)
    >>> result = _basin_trend(
    ...     {month: (2*u.m, 1., 3*u.m**2, [1.])}, basin="B",
    ...     cell_ids=("p",), months=[month], epochs=[t],
    ...     windows=[(t, t+timedelta(days=1))], reference=t,
    ...     weights=[1], unit=u.m)
    >>> result.reason
    'insufficient support'
    """
    _label(basin)
    ids = _ids(cell_ids)
    keys = _ordered(months)
    epochs = _ordered(epochs)
    windows = tuple(_ordered(w) for w in _ordered(windows))
    if (
        not isinstance(monthly, Mapping)
        or not keys
        or len(set(keys)) != len(keys)
        or set(monthly) != set(keys)
    ):
        raise ValueError("Require one explicit basin result per declared month")
    if not isinstance(unit, u.Unit):
        raise TypeError("Expected common observation unit")
    w = np.asarray(weights)
    if (
        hasattr(weights, "units")
        or np.ma.isMaskedArray(weights)
        or w.dtype.kind not in "fiu"
        or w.shape != (len(keys),)
        or not np.isfinite(w).all()
        or np.any(w < 0)
    ):
        raise ValueError("Invalid declared temporal weights")
    values = np.full(len(keys), np.nan)
    valid = np.zeros(len(keys), dtype=bool)
    coverage, areas = [], []
    spatial = None
    fixed_area = fixed_coverage = None
    for i, key in enumerate(keys):
        row = monthly[key]
        if row is None:
            coverage.append(None)
            areas.append(None)
            continue
        value, fraction, area, cells = row
        area_raw = magnitude_in(area, u.m**2)
        a, f, c = map(np.asarray, (area_raw, fraction, cells))
        if (
            hasattr(fraction, "units")
            or hasattr(cells, "units")
            or any(np.ma.isMaskedArray(x) for x in (area_raw, fraction, cells))
            or any(
                x.dtype.kind not in "fiu" or not np.isfinite(x).all() for x in (a, f, c)
            )
            or a.shape != ()
            or f.shape != ()
            or c.shape != (len(ids),)
            or a < 0
            or not 0 <= f <= 1
            or np.any(c < 0)
        ):
            raise ValueError("Invalid basin support declarations")
        coverage.append(float(f))
        areas.append(float(a) * u.m**2)
        if value is None:
            if np.any(c != 0):
                raise ValueError("Unavailable mean cannot carry averaging weights")
            continue
        raw = magnitude_in(value, unit)
        x = np.asarray(raw)
        if (
            np.ma.isMaskedArray(raw)
            or x.dtype.kind not in "fiu"
            or x.shape != ()
            or not np.isfinite(x)
            or a <= 0
            or f <= 0
            or not np.isclose(c.sum(), 1, rtol=8 * np.finfo(float).eps, atol=0)
        ):
            raise ValueError("Invalid available basin mean")
        if spatial is None:
            spatial, fixed_area, fixed_coverage = c.astype(float), float(a), float(f)
        elif not np.array_equal(spatial, c) or fixed_area != a or fixed_coverage != f:
            raise ValueError("Shifting basin coverage or spatial weights")
        values[i] = x
        valid[i] = True
    if np.any(w[valid] <= 0) or np.any(w[~valid] != 0):
        raise ValueError(
            "Temporal weights must be positive for available and zero for missing"
        )
    ((_, dated, reason),) = _monthly_trends(
        [(basin, values * unit, w, valid)],
        months=keys,
        epochs=epochs,
        windows=windows,
        reference=reference,
        max_sites=1,
    )
    temporal = w.astype(float).copy()
    for arr in (valid, temporal, spatial):
        if arr is not None:
            arr.flags.writeable = False
    return _BasinTrend(
        basin,
        ids,
        keys,
        epochs,
        windows,
        reference,
        values * unit,
        valid,
        temporal,
        spatial,
        tuple(coverage),
        tuple(areas),
        dated,
        reason,
    )
