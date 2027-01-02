"""Explicitly weighted training datum response on independent benchmarks."""

from collections.abc import Mapping
from math import fsum
from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.metrology import Quantity

from ._height_eligibility import _height_eligibility
from ._held_out_bias import _declared, _rows


class _ValidationBiasResponse(NamedTuple):
    offset: Quantity
    weights: tuple
    training_raw: ObservationVector
    training_residuals: ObservationVector
    held_out_raw: ObservationVector
    held_out_residuals: ObservationVector


def _validation_bias_response(
    training,
    held_out,
    *,
    weights,
    training_rows,
    held_out_rows,
    withheld_strata,
    training_complete,
    held_out_complete,
    prior_training=(),
):
    """Apply one explicitly weighted training offset to held-out residuals.

    Parameters
    ----------
    training, held_out : ObservationVector
        Already formed observation-minus-prediction height residuals,
        in length units and with signed source responses. Caller declares
        compatible physical conventions, including datum and epoch.
    weights : mapping
        Finite nonnegative dimensionless training weights keyed by the
        exact training IDs. At least one must be positive. No test weight,
        covariance-based fit or refit is inferred.
    training_rows, held_out_rows : iterable
        Existing benchmark eligibility rows with complete direct and
        inherited identities, stratum and epoch/datum/coverage flags.
    withheld_strata : iterable
        Explicit strata disjoint from those used for training.
    training_complete, held_out_complete : bool
        Both must be True to declare provenance complete.
    prior_training : iterable, optional
        Additional complete inherited training evidence.

    Returns
    -------
    _ValidationBiasResponse
        Measured additive prediction offset in metres, normalised weights
        paired with training IDs, and original and offset-subtracted
        measured residual vectors in declared row order.

    Notes
    -----
    The offset is the weighted mean of training residuals. The same
    signed offset is subtracted from each test residual. Centre responses
    about one positively weighted training datum before summation, so common
    datum responses (including unknown ones) cancel before covariance.
    The training-only source paths then induce covariance between held
    residuals. Unknown noncancelling covariance is retained as unknown,
    not assigned a variance or used to infer weights. Unlike the existing
    GLS datum fit, this operation accepts independently supplied weights.
    No masked or ineligible records are silently dropped.

    Examples
    --------
    >>> a = ObservationVector(("t",), Quantity.exact([2]*u.m))
    >>> b = ObservationVector(("v",), Quantity.exact([5]*u.m))
    >>> result = _validation_bias_response(
    ...     a, b, weights={"t": 1},
    ...     training_rows=[("t", "s", ("p",), "train", True, True, True)],
    ...     held_out_rows=[("v", "q", ("r",), "held", True, True, True)],
    ...     withheld_strata=("held",), training_complete=True,
    ...     held_out_complete=True)
    >>> result.held_out_residuals.values.nominal.m_as(u.m).tolist()
    [3.0]
    """
    if training_complete is not True or held_out_complete is not True:
        raise ValueError("Require complete independent benchmark provenance")
    train, evidence, train_strata = _rows(training_rows)
    held, _, _ = _rows(held_out_rows)
    withheld = _declared(withheld_strata)
    if not withheld or withheld & train_strata:
        raise ValueError("Withheld strata overlap training")
    if prior_training is None:
        raise ValueError("Missing prior training lineage")
    train_ok, train_reasons = _height_eligibility(
        train, training=(), withheld_strata=train_strata, training_complete=True
    )
    held_ok, held_reasons = _height_eligibility(
        held,
        training=evidence | _declared(prior_training),
        withheld_strata=withheld,
        training_complete=True,
    )
    if not train_ok.all() or not held_ok.all():
        raise ValueError(f"Ineligible benchmark: {train_reasons}, {held_reasons}")
    train_ids, held_ids = (tuple(row[0] for row in group) for group in (train, held))

    def align(vector, ids):
        if not isinstance(vector, ObservationVector) or set(vector.ids) != set(ids):
            raise ValueError("Incompatible benchmark identities")
        vector = vector.take(ids, require_all=True)
        value = vector.values.to(u.m)
        if any(vector.mask) or not np.isfinite(value.nominal.magnitude).all():
            raise ValueError("Missing or invalid benchmark residual")
        return ObservationVector(ids, value)

    y, z = align(training, train_ids), align(held_out, held_ids)
    if not isinstance(weights, Mapping) or set(weights) != set(train_ids):
        raise ValueError("Expected weights for exactly the training IDs")
    raw = tuple(weights[key] for key in train_ids)
    if any(
        hasattr(value, "units")
        or np.ma.is_masked(value)
        or np.ndim(value)
        or np.asarray(value).dtype.kind not in "fiu"
        for value in raw
    ):
        raise ValueError("Invalid training weights")
    w = np.asarray(raw, dtype=float)
    if not np.isfinite(w).all() or (w < 0).any() or not (w > 0).any():
        raise ValueError("Expected finite nonnegative weights with positive support")
    active = w > 0
    w = w / w.max()
    w = w / fsum(w)
    if np.any(active & (w == 0)):
        raise ValueError("Unrepresentable normalised training weights")

    indices = np.flatnonzero(active)
    values = y.values.nominal.m_as(u.m)[indices]
    anchor = y.values[int(indices[np.argmin(np.abs(values))])]
    # A common level preserves sub-ulp residuals around a large datum.
    # If residuals change sign, centre only the source responses and sum
    # nominal contributions about zero to avoid cancellation at the anchor.
    if values.min() < 0 < values.max():
        anchor = Quantity.from_responses(0.0 * u.m, anchor.responses)
    centred = y.values - anchor
    adjustment = Quantity.exact(0.0 * u.m)
    for i in indices:
        adjustment = adjustment + centred[i] * w[i]
    nominal = fsum(centred.nominal.m_as(u.m)[indices] * w[indices])
    adjustment = Quantity.from_responses(nominal * u.m, adjustment.responses)
    offset = anchor + adjustment
    return _ValidationBiasResponse(
        offset,
        tuple(zip(train_ids, map(float, w), strict=True)),
        y,
        ObservationVector(train_ids, centred - adjustment),
        z,
        ObservationVector(held_ids, (z.values - anchor) - adjustment),
    )
