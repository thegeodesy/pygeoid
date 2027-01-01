"""Design-only diagnostics for dated annual and supplied seasonal terms."""

from collections.abc import Mapping
from datetime import datetime
from types import MappingProxyType
from typing import NamedTuple

import numpy as np

from pygeoid.models._low_degree import _valid_month


class _DesignResolution(NamedTuple):
    singular_values: np.ndarray
    cutoff: float
    rank: int
    condition: float
    retained_condition: float
    null_scaled: np.ndarray


class _ContrastResolution(NamedTuple):
    geometric_null_fraction: float
    weighted_null_fraction: float
    geometrically_estimable: bool
    weighted_estimable: bool


class _TrendResolution(NamedTuple):
    months: tuple
    epochs: tuple
    windows: tuple
    reference: datetime
    valid: np.ndarray
    active_months: tuple
    names: tuple[str, ...]
    design: np.ndarray
    column_scales: np.ndarray
    weight_factors: np.ndarray
    rcond: float
    contrast_tolerance: float
    geometric: _DesignResolution
    weighted: _DesignResolution
    contrasts: Mapping[str, _ContrastResolution]


def _real(value):
    if (
        hasattr(value, "units")
        or np.ma.is_masked(value)
        or np.asarray(value).dtype.kind not in "fiu"
    ):
        raise ValueError("Expected real numerical magnitudes")
    return np.asarray(value, dtype=float)


def _readonly(array):
    array.setflags(write=False)
    return array


def _decompose(design, rcond):
    n, p = design.shape
    if n:
        # Full right basis is needed only for underdetermined designs.
        # In the usual tall case do not allocate an n-by-n left basis.
        _, singular, vt = np.linalg.svd(design, full_matrices=n < p)
    else:
        singular, vt = np.empty(0), np.eye(p)
    cutoff = rcond * max(1.0, float(singular[0]) if singular.size else 0.0)
    rank = int(np.count_nonzero(singular > cutoff))
    retained = float(singular[0] / singular[rank - 1]) if rank else np.inf
    return _DesignResolution(
        _readonly(singular),
        cutoff,
        rank,
        retained if rank == p else np.inf,
        retained,
        _readonly(vt[rank:].T.copy()),
    )


def _trend_resolution(
    months,
    epochs,
    *,
    windows,
    reference,
    weights,
    valid,
    seasonal=None,
    seasonal_scales=None,
    contrasts=None,
    rcond=None,
):
    """Diagnose dated trend and seasonal rank without fitting any data.

    Parameters
    ----------
    months, epochs, windows : iterable
        Original distinct (year, month) labels, actual naive civil
        epochs and explicit half-open coverage windows (start, end),
        as for the existing dated trend fit. Invalid rows remain
        labelled but are excluded from the design.
    reference : datetime
        Explicit naive civil origin; rate is per 365.25 elapsed days.
        No implicit recentering or calendar-month dating.
    weights : array-like
        Numerical independent inverse variance weights, positive and
        finite on active rows. Only their relative values determine
        the weighted design diagnostics.
    valid : array-like of bool
        True marks rows retained in the design. No gap filling.
    seasonal : mapping of str to array-like, optional
        Additional seasonal columns in declared order, with one
        dimensionless numerical response per original row. The
        existing annual sine and cosine remain in the design.
    seasonal_scales : mapping of str to float, optional
        Explicit positive representative uncancelled amplitude for
        each supplied seasonal column, matching seasonal labels.
        Do not scale a nearly vanished response by its realised norm.
    contrasts : mapping of str to array-like, optional
        Each numerical row gives coefficients of a contrast in the
        original parameter units and design column order. Default
        diagnoses each individual parameter, including rate.
    rcond : float, optional
        Explicit relative numerical-rank cutoff in [0,1). Default
        is max(active rows, columns) times float64 machine epsilon,
        the published adjustment rank convention.

    Returns
    -------
    _TrendResolution
        Original dated metadata and mask, active design, named columns,
        applied scales, square-root relative weight factors, singular spectra, rank,
        full/retained condition, scaled right null bases and per-contrast
        null fractions/estimability for geometric and weighted designs.

    Notes
    -----
    Numerical rank retains singular values above rcond times the
    larger of one and the largest singular value of the design after
    explicit column scaling. The base column scales match the
    existing annual trend's geometric rank check: 1, max(1,abs(t)),
    1, 1, with t in Julian years. Weighted diagnostics use the same
    scales and sqrt(weight/max(weight)); a common weight rescaling
    does not alter them. They are not the condition numbers of the
    fitter's separately norm-scaled whitened matrix.

    For B=A/column_scales, transform the contrast c to c/column_scales.
    Its null fraction is the norm of the projection onto the discarded
    right singular vectors relative to its own norm. A contrast is
    numerically estimable if this fraction is at most max(n,p)*eps,
    a rounding-scale orthogonality criterion independent of an
    explicitly tightened rank cutoff. Report the fractions and
    complete spectra rather than declaring a heuristic conditioning
    threshold. Rank-deficient designs may retain some identifiable
    contrasts, and a large condition number does not prove physical
    non-identifiability. No data, trend estimate, noise scale or
    seasonal covariance is inferred.

    Examples
    --------
    >>> from datetime import timedelta
    >>> origin = datetime(2020, 1, 15)
    >>> times = [origin + timedelta(days=365.25*i) for i in range(4)]
    >>> report = _trend_resolution(
    ...     [(t.year, t.month) for t in times], times,
    ...     windows=[(t, t + timedelta(days=1)) for t in times],
    ...     reference=origin, weights=[1]*4, valid=[True]*4)
    >>> report.geometric.rank
    2
    >>> report.contrasts["rate"].geometrically_estimable
    True
    >>> report.contrasts["annual_cosine"].geometrically_estimable
    False
    """
    months, epochs, windows = tuple(months), tuple(epochs), tuple(windows)
    if (
        len(months) != len(epochs)
        or len(windows) != len(epochs)
        or not all(_valid_month(m) for m in months)
        or len(set(months)) != len(months)
    ):
        raise ValueError("Invalid or duplicate month labels")

    def naive(t):
        return isinstance(t, datetime) and t.tzinfo is None and not t.fold

    if not naive(reference):
        raise ValueError("Explicit naive civil reference required")
    elapsed = []
    for t, (start, end) in zip(epochs, windows, strict=True):
        if not all(map(naive, (t, start, end))) or not start <= t < end:
            raise ValueError("Invalid epoch or coverage window")
        elapsed.append((t - reference).total_seconds() / 86400)

    mask, w = np.asarray(valid), _real(weights)
    if (
        np.ma.is_masked(valid)
        or mask.dtype != bool
        or mask.shape != (len(months),)
        or w.shape != mask.shape
        or not np.isfinite(w[mask]).all()
        or np.any(w[mask] <= 0)
    ):
        raise ValueError("Invalid observation support")

    days = np.asarray(elapsed, dtype=float)[mask]
    years = days / 365.25
    angle = 2 * np.pi * (np.remainder(days, 365.25) / 365.25)
    names = ["constant", "rate", "annual_sine", "annual_cosine"]
    columns = [np.ones_like(years), years, np.sin(angle), np.cos(angle)]
    scales = [1.0, max(1.0, np.max(np.abs(years)) if years.size else 0.0), 1.0, 1.0]
    if seasonal is None:
        seasonal = {}
    if seasonal_scales is None:
        seasonal_scales = {}
    if (
        not isinstance(seasonal, Mapping)
        or not isinstance(seasonal_scales, Mapping)
        or set(seasonal) != set(seasonal_scales)
    ):
        raise ValueError("Explicit seasonal column scales required")
    for name, values in seasonal.items():
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("Invalid seasonal column name")
        full, scale = _real(values), _real(seasonal_scales[name])
        if (
            full.shape != mask.shape
            or not np.isfinite(full[mask]).all()
            or scale.ndim
            or not np.isfinite(scale)
            or scale <= 0
        ):
            raise ValueError("Invalid seasonal response or column scale")
        names.append(name)
        columns.append(full[mask])
        scales.append(float(scale))
    names = tuple(names)
    scales = np.asarray(scales, dtype=float)
    design = np.column_stack(columns)
    n, p = design.shape
    roundoff = float(max(n, p) * np.finfo(float).eps)
    if rcond is None:
        rcond = roundoff
    else:
        rc = _real(rcond)
        if rc.ndim or not np.isfinite(rc) or not 0 <= rc < 1:
            raise ValueError("Expected relative rank cutoff in [0,1)")
        rcond = float(rc)

    with np.errstate(over="raise", invalid="raise", divide="raise"):
        scaled = design / scales
        # Divide square roots, not weights, to avoid underflow of
        # representable relative row factors at extreme dynamic ranges.
        relative = np.sqrt(w[mask])
        if n:
            relative /= np.max(relative)
        geometric = _decompose(scaled, rcond)
        weighted = _decompose(relative[:, None] * scaled, rcond)

    if contrasts is None:
        contrasts = dict(zip(names, np.eye(p), strict=True))
    if not isinstance(contrasts, Mapping):
        raise ValueError("Expected named parameter contrasts")

    result = {}
    for name, coefficients in contrasts.items():
        weights = _real(coefficients)
        if (
            not isinstance(name, str)
            or not name.strip()
            or weights.shape != (p,)
            or not np.isfinite(weights).all()
        ):
            raise ValueError("Invalid labelled contrast")
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            normal = weights / scales
        maximum = np.max(np.abs(normal))
        if maximum:
            normal /= maximum
            normal /= np.linalg.norm(normal)
        fractions = [
            float(np.linalg.norm(normal @ item.null_scaled))
            for item in (geometric, weighted)
        ]
        result[name] = _ContrastResolution(
            *fractions, *(bool(fraction <= roundoff) for fraction in fractions)
        )

    return _TrendResolution(
        months,
        epochs,
        windows,
        reference,
        _readonly(mask.copy()),
        tuple(m for m, keep in zip(months, mask, strict=True) if keep),
        names,
        _readonly(design),
        _readonly(scales),
        _readonly(relative),
        rcond,
        roundoff,
        geometric,
        weighted,
        MappingProxyType(result),
    )
