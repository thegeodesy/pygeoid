"""Leave one complete geographic stratum out of a constant datum fit."""

from typing import NamedTuple

from thegeodesy.analysis import RankError
from thegeodesy.data import ObservationVector

from ._held_out_bias import _declared, _held_out_bias, _HeldOutBias, _rows
from ._regional_comparison import _regional_comparison, _RegionalComparison


class _RegionalFold(NamedTuple):
    fit: _HeldOutBias | None
    score: _RegionalComparison | None
    failure: str | None


def _regional_holdout(
    observation,
    prediction,
    *,
    rows,
    strata,
    offset_id,
    prior_training,
    provenance_complete,
    kind,
    conventions,
):
    """Fit a separate additive prediction offset for every withheld region.

    Use the measured (ObservationVector, conventions) pairs and seven-field
    row provenance layout of _held_out_bias, with explicit complete ancestor
    and prior model/training identities. Strata are unique, nonempty names
    declaring the entire geographical partition; each row has exactly one.
    This is a check of declared geographic membership, not of coordinates.

    Each fold fits only the complement by residual-covariance GLS and
    evaluates observed minus predicted height (metres) before and after
    subtracting that constant. Report regional descriptive RMS and mean
    for the withheld rows only, with no aggregation across folds. Signed
    measured responses (including common stochastic sources) and training
    gain/row identities remain in the fit. Folds need not be statistically
    independent. Empty, ineligible or unfit folds retain a failure reason and
    no scores or fitted values; they are not replaced by zeros or global fits.
    No tide/epoch/datum conversion (including ICGEM 2023 conventions) is made.
    """
    if (
        provenance_complete is not True
        or prior_training is None
        or isinstance(strata, (str, bytes))
    ):
        raise ValueError("Explicit complete provenance and strata required")
    prior_training = tuple(_declared(prior_training))
    strata = tuple(strata)
    if (
        not strata
        or any(not isinstance(g, str) for g in strata)
        or len(_declared(strata)) != len(strata)
    ):
        raise ValueError("Unique explicit region names required")
    rows, _, groups = _rows(rows)
    ids = tuple(row[0] for row in rows)
    if (
        any(not isinstance(k, str) for k in ids)
        or len(set(ids)) != len(ids)
        or not groups <= set(strata)
    ):
        raise ValueError("Unique labelled rows in declared strata required")
    for vector, metadata in (observation, prediction):
        if (
            not isinstance(vector, ObservationVector)
            or metadata != conventions
            or set(vector.ids) != set(ids)
        ):
            raise ValueError("Incompatible benchmark identities or conventions")

    def subset(pair, selected):
        vector, metadata = pair
        return vector.take(tuple(row[0] for row in selected)), metadata

    folds = {}
    for stratum in strata:
        train = tuple(row for row in rows if row[3] != stratum)
        held = tuple(row for row in rows if row[3] == stratum)
        if not train or not held:
            folds[stratum] = _RegionalFold(None, None, "Empty training or held support")
            continue
        try:
            fit = _held_out_bias(
                subset(observation, train),
                subset(prediction, train),
                subset(observation, held),
                subset(prediction, held),
                offset_id=offset_id,
                training_rows=train,
                held_out_rows=held,
                prior_training=prior_training,
                withheld_strata=(stratum,),
                training_complete=True,
                held_out_complete=True,
                kind=kind,
                conventions=conventions,
            )
            mask = [True] * len(held)
            score = _regional_comparison(
                fit.held_out_raw.values.nominal,
                fit.held_out_residuals.values.nominal,
                labels=fit.held_out_raw.ids,
                groups=[stratum] * len(held),
                native_left=mask,
                native_right=mask,
                common=mask,
                exclusion_reasons=[()] * len(held),
                aggregation="pooled",
            )
        except (ValueError, RankError) as error:
            folds[stratum] = _RegionalFold(None, None, str(error))
        else:
            folds[stratum] = _RegionalFold(fit, score, None)
    return folds
