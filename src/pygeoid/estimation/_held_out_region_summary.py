"""Descriptive pooling of existing disjoint regional holdout folds."""

from collections.abc import Mapping
from math import fsum
from types import MappingProxyType
from typing import NamedTuple

import numpy as np
from thegeodesy import u

from ._height_eligibility import _height_eligibility
from ._held_out_bias import _declared, _HeldOutBias, _rows
from ._regional_comparison import _regional_comparison, _RegionalComparison
from ._regional_holdout import _RegionalFold


class _RegionLedger(NamedTuple):
    training_regions: tuple[str, ...]
    training_ids: tuple[str, ...]
    held_ids: tuple[str, ...]
    included: int
    excluded: int
    fold: _RegionalFold


class _HeldOutRegionSummary(NamedTuple):
    regions: Mapping
    pooled: _RegionalComparison
    equal_regions: _RegionalComparison
    equal_mean: tuple
    included: int
    excluded: int


def _held_out_region_summary(folds, *, rows, prior_training, provenance_complete):
    """Pool existing regional holdout residuals without refitting.

    Parameters
    ----------
    folds : mapping of str to _RegionalFold
        Existing leave-one-region-out results, in declared region order.
        A failed or empty fold has neither a fit nor scores.
    rows : iterable
        Original seven-field benchmark provenance rows supplied to the
        regional holdout, including complete ancestor identities.
    prior_training : iterable
        Explicit prior model/training dependencies, as in the fold fit.
    provenance_complete : bool
        True explicitly declares complete provenance.

    Returns
    -------
    _HeldOutRegionSummary
        Per-region ledger retaining the original fold, its declared
        training complement (regions and observation IDs), held IDs
        and included/excluded counts. Failed folds have zero included
        rows; empty folds remain in the ledger. Pooled and equal-region
        scores of raw and offset-adjusted observed-minus-predicted
        residuals are in metres. Equal-region mean weights each nonempty
        successful region equally; equal-region RMS is the square root
        of the mean of regional mean squared residuals.

    Notes
    -----
    Successful folds must use precisely their original training
    complement and independent held-out support. Identity and ancestor
    overlaps (including prior training) are rejected if a purported
    successful fold would violate the declared eligibility. A failed
    fold is retained, not salvaged or scored as zero. Original measured
    responses remain available on each fold. The pooled summaries are
    descriptive, not uncertainty or independence estimates; training
    complements overlap across folds and no covariance is discarded
    from the original fits. No datum, frame, tide or epoch conversion.

    Examples
    --------
    >>> failed = _RegionalFold(None, None, "Empty training support")
    >>> summary = _held_out_region_summary(
    ...     {"A": failed}, rows=[("p", "site", ("source",), "A", True, True, True)],
    ...     prior_training=(), provenance_complete=True)
    >>> summary.included, summary.excluded, summary.equal_regions.aggregate_rms
    (0, 1, (None, None))
    """
    if (
        provenance_complete is not True
        or prior_training is None
        or not isinstance(folds, Mapping)
        or not folds
        or any(not isinstance(g, str) for g in folds)
        or len(_declared(folds)) != len(folds)
    ):
        raise ValueError("Explicit complete provenance and region folds required")
    prior = _declared(prior_training)
    rows, _, groups = _rows(rows)
    ids = tuple(row[0] for row in rows)
    if (
        any(not isinstance(key, str) for key in ids)
        or len(set(ids)) != len(ids)
        or not groups <= set(folds)
    ):
        raise ValueError("Unique observation IDs in declared regions required")
    by_id = {key: i for i, key in enumerate(ids)}
    raw = np.full(len(ids), np.nan)
    shifted = raw.copy()
    common = np.zeros(len(ids), dtype=bool)
    reasons = [()] * len(ids)
    ledger = {}
    conventions = None
    for region, fold in folds.items():
        if not isinstance(fold, _RegionalFold):
            raise TypeError("Expected an existing regional fold")
        train = tuple(r for r in rows if r[3] != region)
        held = tuple(r for r in rows if r[3] == region)
        training_ids = tuple(r[0] for r in train)
        held_ids = tuple(r[0] for r in held)
        training_regions = tuple(g for g in folds if any(r[3] == g for r in train))
        if fold.failure is not None:
            if (
                not isinstance(fold.failure, str)
                or not fold.failure.strip()
                or fold.fit is not None
                or fold.score is not None
            ):
                raise ValueError("Inconsistent failed regional fold")
            for key in held_ids:
                reasons[by_id[key]] = (fold.failure,)
            included = 0
        else:
            fit, score = fold.fit, fold.score
            if (
                not isinstance(fit, _HeldOutBias)
                or not isinstance(score, _RegionalComparison)
                or not held
                or not train
            ):
                raise ValueError("Incomplete successful regional fold")
            if conventions is None:
                conventions = fit.conventions
            if (
                fit.conventions != conventions
                or fit.training_raw.ids != training_ids
                or fit.training_residuals.ids != training_ids
                or any(fit.training_raw.mask)
                or any(fit.training_residuals.mask)
                or fit.held_out_raw.ids != held_ids
                or fit.held_out_residuals.ids != held_ids
                or score.labels != held_ids
                or not score.common.all()
                or tuple(score.regions) != (region,)
            ):
                raise ValueError(
                    "Incompatible fold identities, training complement or conventions"
                )
            _, evidence, train_groups = _rows(train)
            train_ok, _ = _height_eligibility(
                train, training=(), withheld_strata=train_groups, training_complete=True
            )
            held_ok, _ = _height_eligibility(
                held,
                training=evidence | prior,
                withheld_strata=(region,),
                training_complete=True,
            )
            if not train_ok.all() or not held_ok.all():
                raise ValueError("Ineligible or leaking successful regional fold")
            indices = [by_id[key] for key in held_ids]
            for destination, vector in (
                (raw, fit.held_out_raw),
                (shifted, fit.held_out_residuals),
            ):
                values = vector.values.nominal.m_as(u.m)
                if any(vector.mask) or not np.isfinite(values).all():
                    raise ValueError("Missing successful held-out residual")
                destination[indices] = values
            common[indices] = True
            included = len(held_ids)
        ledger[region] = _RegionLedger(
            training_regions,
            training_ids,
            held_ids,
            included,
            len(held_ids) - included,
            fold,
        )
    kwargs = dict(
        labels=ids,
        groups=[r[3] for r in rows],
        native_left=common,
        native_right=common,
        common=common,
        exclusion_reasons=reasons,
    )
    pooled, equal = (
        _regional_comparison(raw * u.m, shifted * u.m, aggregation=mode, **kwargs)
        for mode in ("pooled", "equal-strata")
    )
    means = []
    for i in range(2):
        values = [
            score["common"][i]["mean"].m_as(u.m)
            for score in equal.regions.values()
            if score["common"][i]["count"]
        ]
        means.append(fsum(x / len(values) for x in values) * u.m if values else None)
    included = int(common.sum())
    return _HeldOutRegionSummary(
        MappingProxyType(ledger),
        pooled,
        equal,
        tuple(means),
        included,
        len(ids) - included,
    )
