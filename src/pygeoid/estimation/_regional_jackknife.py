"""Descriptive sensitivity of paired bias to deleting a declared region."""

from math import fsum
from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in

from ._benchmark_pairs import _benchmark_pairs
from ._height_residuals import _scaled_deviations
from ._held_out_bias import _declared


class _RegionalReplicate(NamedTuple):
    region: object
    omitted: tuple
    retained: tuple
    bias: u.Quantity | None


class _RegionalJackknife(NamedTuple):
    labels: tuple
    common: np.ndarray
    exclusions: tuple
    unavailable: tuple
    aggregation: str
    bias: u.Quantity
    replicates: tuple[_RegionalReplicate, ...]
    replicate_mean: u.Quantity
    sensitivity: u.Quantity


def _mean(x):
    _, exponent = np.frexp(np.max(np.abs(x)))
    value = np.ldexp(fsum(np.ldexp(x, -exponent)) / len(x), exponent)
    if not np.isfinite(value):
        raise ValueError("Unrepresentable paired bias")
    return value


def _regional_jackknife(
    h,
    height,
    left,
    right,
    *,
    rows,
    training,
    withheld_strata,
    training_complete,
    kind,
    groups,
    valid,
    conventions,
    aggregation,
):
    """Compute delete-one-region paired-bias estimates on common support.

    Parameters
    ----------
    h, height : pint.Quantity
        Paired ellipsoidal and orthometric or normal benchmark heights.
    left, right : tuple
        Predictions (IDs, length values, validity flags, conventions), as
        in the existing benchmark pairing operation.
    rows, training, withheld_strata, training_complete
        Existing independence declarations: training must include complete
        original and inherited training evidence of both predictions.
        Unknown training completeness is refused. No predictions are fitted.
    kind, groups, valid, conventions
        Existing benchmark pair declarations, including one explicit
        geographic region per row and common observation convention.
    aggregation : {'pooled', 'equal-strata'}
        Mean paired residual difference across rows, or mean of the
        nonempty regional means with equal weight per region.

    Returns
    -------
    _RegionalJackknife
        Common eligibility, exclusion evidence, full paired bias in metres
        (left residual minus right residual), every regional deletion and
        its retained IDs and estimate, mean of nonempty deletion estimates
        and descriptive sensitivity. A region with no eligible rows has
        no deletion estimate, and fewer than two nonempty regions raises.

    Notes
    -----
    Hold predictions, training exclusions, common coverage and aggregation
    fixed in each deletion. The reported sensitivity is
    sqrt((g-1)/g * sum((b_i - mean(b_i))**2)) over g nonempty regions.
    This is a descriptive delete-region diagnostic, not a population
    standard error, interval estimate, covariance or independence claim,
    particularly for unequal regions. No datum correction is fitted.

    Examples
    --------
    >>> ids = ("a","b")
    >>> meta = ("F","epoch","zero-tide","geoid","datum")
    >>> rows = [(k,k,[],k,True,True,True) for k in ids]
    >>> left = (ids, [0,0]*u.m, [True,True], meta)
    >>> right = (ids, [2,4]*u.m, [True,True], meta)
    >>> r = _regional_jackknife([10,10]*u.m, [1,1]*u.m, left, right,
    ...     rows=rows, training=(), withheld_strata=ids, training_complete=True,
    ...     kind="orthometric-geoid", groups=ids, valid=[True,True],
    ...     conventions=meta, aggregation="pooled")
    >>> float(r.bias.magnitude), [float(t.bias.magnitude) for t in r.replicates]
    (3.0, [4.0, 2.0])
    """
    if training_complete is not True:
        raise ValueError("Require explicit complete training provenance")
    if aggregation not in ("pooled", "equal-strata"):
        raise ValueError("Expected explicit paired bias aggregation")
    group = np.asarray(groups, dtype=object)
    rows = tuple(
        (key, station, _declared(ancestors), region, *flags)
        for key, station, ancestors, region, *flags in rows
    )
    for key, station, _, region, *_ in rows:
        _declared((key, station, region))
    _declared(groups)
    left = (tuple(left[0]), *left[1:])
    right = (tuple(right[0]), *right[1:])
    ids, common, reasons, unavailable, _ = _benchmark_pairs(
        h,
        height,
        left,
        right,
        rows=rows,
        training=_declared(training),
        withheld_strata=_declared(withheld_strata),
        training_complete=training_complete,
        kind=kind,
        groups=groups,
        valid=valid,
        conventions=conventions,
    )

    # The common observed height cancels analytically. Subtracting two
    # rounded residuals can hide a small difference between predictions.
    def aligned(prediction):
        index = {key: i for i, key in enumerate(prediction[0])}
        values = np.asarray(magnitude_in(prediction[1], u.m), dtype=float)
        return values[[index[key] for key in ids]]

    with np.errstate(over="ignore", invalid="ignore"):
        paired = aligned(right) - aligned(left)
    if not np.isfinite(paired[common]).all():
        raise ValueError("Unrepresentable paired residual difference")
    names = tuple(dict.fromkeys(group))
    masks = tuple(common & (group == name) for name in names)
    active = tuple(i for i, mask in enumerate(masks) if mask.any())
    if len(active) < 2:
        raise ValueError("Require at least two valid regions")

    def estimate(mask):
        if aggregation == "pooled":
            return _mean(paired[mask])
        means = [_mean(paired[mask & m]) for m in masks if (mask & m).any()]
        return _mean(np.asarray(means))

    def labels(mask):
        return tuple(k for k, ok in zip(ids, mask, strict=True) if ok)

    replicates = []
    values = []
    for name, mask in zip(names, masks, strict=True):
        retained = common & ~mask
        bias = None
        if mask.any():
            value = estimate(retained)
            values.append(value)
            bias = value * u.m
        replicates.append(
            _RegionalReplicate(name, labels(mask), labels(retained), bias)
        )
    values = np.asarray(values)
    deviations, exponent = _scaled_deviations(values)
    # (g-1)/g sum of squared deviations, evaluated on scaled values.
    with np.errstate(over="ignore"):
        sensitivity = np.ldexp(
            np.sqrt((len(values) - 1) * np.mean(deviations**2)), exponent
        )
    if not np.isfinite(sensitivity):
        raise ValueError("Unrepresentable regional sensitivity")
    return _RegionalJackknife(
        ids,
        common,
        reasons,
        unavailable,
        aggregation,
        estimate(common) * u.m,
        tuple(replicates),
        _mean(values) * u.m,
        sensitivity * u.m,
    )
