"""Matched comparison of two explicitly compatible height predictions."""

import numpy as np

from ._height_eligibility import _height_eligibility
from ._height_residuals import _height_residuals


def _benchmark_pairs(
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
):
    """Predictions are (IDs, values, valid flags, conventions).

    Compare the same explicit frame, epoch, tide system, height type and
    datum. True flags denote retained observations and predictions.
    """
    rows = tuple(rows)
    ids = tuple(r[0] for r in rows)
    if (
        not isinstance(conventions, tuple)
        or len(conventions) != 5
        or not all(isinstance(x, str) and x.strip() for x in conventions)
        or conventions[3]
        != {"orthometric-geoid": "geoid", "normal-quasigeoid": "quasigeoid"}.get(kind)
        or np.ma.is_masked(valid)
        or np.asarray(valid).dtype != bool
        or np.shape(valid) != (len(ids),)
    ):
        raise ValueError("Explicit compatible conventions and validity flags required")
    e, reasons = _height_eligibility(
        rows,
        training=training,
        withheld_strata=withheld_strata,
        training_complete=training_complete,
    )
    values = []
    masks = []
    for labels, prediction, mask, metadata in (left, right):
        labels = tuple(labels)
        if (
            len(set(labels)) != len(labels)
            or set(labels) != set(ids)
            or metadata != conventions
            or np.shape(prediction) != (len(labels),)
        ):
            raise ValueError("Incompatible prediction identity or convention")
        if (
            np.ma.is_masked(mask)
            or np.asarray(mask).dtype != bool
            or np.shape(mask) != (len(labels),)
        ):
            raise ValueError("Invalid prediction mask")
        index = {k: i for i, k in enumerate(labels)}
        i = [index[k] for k in ids]
        values.append(prediction[i])
        masks.append(np.asarray(mask)[i])
    support = np.asarray(valid) & masks[0] & masks[1]
    results = tuple(
        _height_residuals(
            h,
            height,
            v,
            kind=kind,
            groups=groups,
            valid=support,
            independent=e,
            datum_compatible=True,
        )
        for v in values
    )
    return (
        ids,
        e & support,
        reasons,
        tuple(k for k, ok in zip(ids, support, strict=True) if not ok),
        results,
    )
