"""Weighted RMS contrasts on one explicitly common validation support."""

from collections.abc import Mapping
from math import fsum, hypot, isfinite
from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in

from ._regional_comparison import _regional_comparison


class _PairedRMS(NamedTuple):
    count: int
    left: u.Quantity | None
    right: u.Quantity | None
    difference: u.Quantity | None


class _PairedValidationRMS(NamedTuple):
    labels: tuple
    common: np.ndarray
    exclusions: tuple
    weights: tuple
    regions: dict
    aggregate: _PairedRMS
    aggregation: str


def _paired_validation_rms(
    left,
    right,
    *,
    labels,
    groups,
    native_left,
    native_right,
    common,
    exclusion_reasons,
    weights,
    aggregation,
):
    """Compare weighted raw residual RMS on compulsory common support.

    Parameters
    ----------
    left, right : pint.Quantity
        Signed, already aligned length residuals in observation-minus-
        prediction convention, with compatible physical declarations.
    labels, groups : ordered sequence of str
        Unique benchmark IDs and one geographic stratum per benchmark.
    native_left, native_right, common : array-like of bool
        Per-model native validity and explicit common support, in label
        order. Common must be a nonempty subset of both native masks.
    exclusion_reasons : sequence of tuple of str
        Explicit common exclusion evidence, as in regional comparison.
    weights : mapping
        One finite nonnegative dimensionless weight per benchmark ID,
        strictly positive on common support. Only a single common
        weight mapping is accepted for both models.
    aggregation : {'pooled', 'equal-strata'}
        Pooled normalises the weights across common rows; equal-strata
        gives each nonempty common stratum equal total weight, preserving
        the supplied within-stratum relative weights.

    Returns
    -------
    _PairedValidationRMS
        Ordered labels, common mask, exclusion ledger, effective
        aggregate weights keyed by label (zero outside common), weighted
        scores per declared stratum and aggregate RMS of both residual
        sets in metres. Signed difference is right RMS minus left RMS;
        empty strata have None scores, not zero. No native-only score
        is used in a paired contrast.

    Notes
    -----
    RMS = sqrt(sum(w*r²)) after normalising nonnegative weights to one.
    Use a scaled Euclidean norm (hypot) of sqrt(w)*r rather than
    explicitly squaring potentially large residuals. Difference is
    the difference of the two binary64 RMS values, not RMS of rowwise
    differences or a mean of regional RMS values. This is descriptive
    validation, not covariance propagation, a datum fit, or evidence
    of physical independence beyond the supplied exclusion ledger.

    Examples
    --------
    >>> result = _paired_validation_rms(
    ...     [1, 3]*u.m, [2, 4]*u.m, labels=("a", "b"), groups=("R", "R"),
    ...     native_left=[True, True], native_right=[True, True],
    ...     common=[True, True], exclusion_reasons=((), ()),
    ...     weights={"a": 3, "b": 1}, aggregation="pooled")
    >>> round(float(result.aggregate.left.m_as(u.m)), 6)
    1.732051
    >>> round(float(result.aggregate.difference.m_as(u.m)), 6)
    0.913701
    """
    # Existing helper checks identities, native masks, common evidence
    # and finite valid residuals, including all declared regions.
    checked = _regional_comparison(
        left,
        right,
        labels=labels,
        groups=groups,
        native_left=native_left,
        native_right=native_right,
        common=common,
        exclusion_reasons=exclusion_reasons,
        aggregation=aggregation,
    )
    labels, shared = checked.labels, checked.common
    if not shared.any():
        raise ValueError("Paired RMS requires nonempty common support")
    if not isinstance(weights, Mapping) or set(weights) != set(labels):
        raise ValueError("Expected one common weight per benchmark ID")
    raw = tuple(weights[key] for key in labels)
    if any(
        hasattr(value, "units")
        or np.ma.is_masked(value)
        or np.ndim(value)
        or np.asarray(value).dtype.kind not in "fiu"
        for value in raw
    ):
        raise ValueError("Invalid common benchmark weight")
    w = np.asarray(raw, dtype=float)
    if not np.isfinite(w).all() or (w < 0).any() or (w[shared] <= 0).any():
        raise ValueError("Expected finite positive weights on common support")
    groups = np.asarray(groups, dtype=object)
    x, y = (
        np.asarray(magnitude_in(values, u.m), dtype=float) for values in (left, right)
    )

    def normalise(mask):
        values = w[mask] / w[mask].max()
        values = values / fsum(values)
        if np.any(values == 0):
            raise ValueError("Unrepresentable common benchmark weight")
        return values

    def score(mask, normalised):
        if not mask.any():
            return _PairedRMS(0, None, None, None)
        a, b = (hypot(*(np.sqrt(normalised) * values[mask])) for values in (x, y))
        if not isfinite(a) or not isfinite(b):
            raise ValueError("Unrepresentable paired RMS")
        return _PairedRMS(int(mask.sum()), a * u.m, b * u.m, (b - a) * u.m)

    effective = np.zeros(len(labels))
    regions = {}
    for name in checked.regions:
        mask = shared & (groups == name)
        local = normalise(mask) if mask.any() else np.empty(0)
        effective[mask] = local
        regions[name] = score(mask, local)
    if aggregation == "pooled":
        effective[shared] = normalise(shared)
    else:
        effective[shared] /= sum(row.count > 0 for row in regions.values())
        if np.any(effective[shared] == 0):
            raise ValueError("Unrepresentable equal-strata weight")
    return _PairedValidationRMS(
        labels,
        shared,
        checked.exclusions,
        tuple(zip(labels, map(float, effective), strict=True)),
        regions,
        score(shared, effective[shared]),
        aggregation,
    )
