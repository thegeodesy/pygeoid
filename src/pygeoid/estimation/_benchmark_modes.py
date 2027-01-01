"""Joint covariance of matched independently eligible height comparisons."""

from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.metrology import Quantity

from ._height_eligibility import _height_eligibility


class _BenchmarkModes(NamedTuple):
    ids: tuple[str, ...]
    eligible: np.ndarray
    reasons: tuple
    active_ids: tuple[str, ...]
    joint: Quantity
    covariance: u.Quantity


def _benchmark_modes(
    observation,
    left,
    right,
    *,
    rows,
    training,
    withheld_strata,
    training_complete,
    kind,
    conventions,
):
    """Form residuals and contrast with common signed error sources.

    observation, left and right are pairs of (ObservationVector, conventions);
    the common observation is the already formed h-H or h-normal-height
    difference. Convention tuples contain frame, epoch, tide, height kind
    and datum, all declared and identical. Each vector must explicitly
    contain the same eligible and ineligible benchmark IDs.

    Return original IDs, combined eligibility and per-row exclusion reasons,
    active IDs in original order, and joint measurement and covariance in
    metres and squared metres. Joint ordering is left residuals, right
    residuals, then left-minus-right residual contrast, each in active ID
    order. Unknown contributing covariance raises rather than assigning
    zero. No independent errors, datum fit or centring are inferred.
    """
    rows = tuple(rows)
    ids = tuple(row[0] for row in rows)
    if (
        not isinstance(conventions, tuple)
        or len(conventions) != 5
        or not all(isinstance(x, str) and x.strip() for x in conventions)
        or conventions[3]
        != {"orthometric-geoid": "geoid", "normal-quasigeoid": "quasigeoid"}.get(kind)
    ):
        raise ValueError("Explicit compatible conventions required")
    eligible, reasons = _height_eligibility(
        rows,
        training=training,
        withheld_strata=withheld_strata,
        training_complete=training_complete,
    )
    measurements, masks = [], []
    for vector, metadata in (observation, left, right):
        if (
            not isinstance(vector, ObservationVector)
            or metadata != conventions
            or set(vector.ids) != set(ids)
        ):
            raise ValueError("Incompatible benchmark identities or conventions")
        matched = vector.take(ids, require_all=True)
        measurements.append(matched.values.to(u.m))
        masks.append(np.asarray(matched.mask))
    reasons = tuple(
        (
            *reason,
            *(
                f"{name} masked"
                for name, flags in zip(
                    ("observation", "left prediction", "right prediction"),
                    masks,
                    strict=True,
                )
                if flags[i]
            ),
        )
        for i, reason in enumerate(reasons)
    )
    eligible = eligible & ~np.logical_or.reduce(masks)
    if not eligible.any():
        raise ValueError("No matched eligible benchmarks")
    active = tuple(key for key, ok in zip(ids, eligible, strict=True) if ok)
    obs, a, b = (value[eligible] for value in measurements)
    # Use the contrast directly to cancel the common observation exactly.
    parts = (obs - a, obs - b, b - a)
    joint = Quantity.stack(part[i] for part in parts for i in range(len(active)))
    return _BenchmarkModes(
        ids, eligible, reasons, active, joint, joint.covariance(joint)
    )
