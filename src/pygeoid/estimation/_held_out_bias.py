"""Train one datum shift and propagate it to disjoint benchmarks."""

from typing import NamedTuple

import numpy as np
from thegeodesy import analysis, u
from thegeodesy.data import ObservationVector
from thegeodesy.metrology import Quantity, propagate

from ._height_eligibility import _height_eligibility, _identities


class _HeldOutBias(NamedTuple):
    offset_id: str
    conventions: tuple
    offset: Quantity
    gain: np.ndarray
    training_raw: ObservationVector
    training_residuals: ObservationVector
    held_out_raw: ObservationVector
    held_out_residuals: ObservationVector


def _declared(values):
    """Reject unknown or padded identities before testing for overlap."""
    identities = _identities(values)
    for key in identities:
        if isinstance(key, str) and (
            key != key.strip() or key.casefold() in ("unknown", "unspecified", "none")
        ):
            raise ValueError("Missing or ambiguous benchmark identity")
    return identities


def _rows(rows):
    """Keep complete declared ancestral identities with each benchmark."""
    result = []
    evidence = set()
    strata = set()
    for key, station, ancestors, stratum, epoch, datum, covered in rows:
        if ancestors is None or isinstance(ancestors, (str, bytes)):
            raise ValueError("Missing benchmark source lineage")
        ancestors = tuple(ancestors)
        if not ancestors:
            raise ValueError("Missing benchmark source lineage")
        evidence.update(_declared((key, station)))
        evidence.update(_declared(ancestors))
        strata.update(_declared((stratum,)))
        result.append((key, station, ancestors, stratum, epoch, datum, covered))
    if not result:
        raise ValueError("Empty benchmark support")
    return tuple(result), evidence, strata


def _residual(observation, prediction, ids, conventions):
    values = []
    for vector, metadata in (observation, prediction):
        if (
            not isinstance(vector, ObservationVector)
            or metadata != conventions
            or set(vector.ids) != set(ids)
        ):
            raise ValueError("Incompatible benchmark identities or conventions")
        matched = vector.take(ids, require_all=True)
        value = matched.values.to(u.m)
        if any(matched.mask) or value.uncertainty.missing:
            raise ValueError("Missing benchmark values or unresolved source lineage")
        values.append(value)
    residual = values[0] - values[1]
    if not np.isfinite(residual.nominal.magnitude).all():
        raise ValueError("Nonfinite benchmark residual")
    return residual


def _held_out_bias(
    training_observation,
    training_prediction,
    held_out_observation,
    held_out_prediction,
    *,
    offset_id,
    training_rows,
    held_out_rows,
    prior_training,
    withheld_strata,
    training_complete,
    held_out_complete,
    kind,
    conventions,
):
    """Fit one additive prediction offset and evaluate without refitting.

    Observations/predictions each supply (ObservationVector, conventions)
    as in matched height comparisons: observation is h-H or h-normal-height
    in length units. Use identical (frame, epoch, tide, height kind, datum)
    conventions, and explicitly labelled training and held-out rows in the
    existing eligibility tuple layout. Each row requires its complete
    (possibly transitively inherited) ancestor identities, not an empty or
    unknown lineage. prior_training gives further model/training identities
    including inherited dependencies. Both completeness declarations must
    be true; withheld strata must be disjoint from actual training strata.

    No ineligible or masked records are silently discarded. The training
    residual covariance is derived from its signed measured sources and
    must be known and positive definite, with at least two training rows.
    Fit the one constant parameter by GLS, preserving the training gain and
    signed offset sources. Subtract the same fitted offset from both raw
    residual vectors; the held-out observations never enter the fit or
    weighting. Output measured metres in declared row order. Shared
    stochastic sources may correlate independent benchmark records; use
    the same Source identity for those effects and retain their signs.
    This is conditional on the explicitly declared provenance, not proof
    of scientific independence, a datum conversion or a spatial fit.
    """
    expected_kind = {
        "orthometric-geoid": "geoid",
        "normal-quasigeoid": "quasigeoid",
    }.get(kind)
    if (
        not isinstance(offset_id, str)
        or not offset_id.strip()
        or not isinstance(conventions, tuple)
        or len(conventions) != 5
        or any(
            not isinstance(x, str)
            or not x.strip()
            or x.strip().casefold() in ("unknown", "unspecified", "none")
            for x in conventions
        )
        or conventions[2] not in ("zero-tide", "mean-tide", "tide-free")
        or conventions[3] != expected_kind
        or training_complete is not True
        or held_out_complete is not True
    ):
        raise ValueError(
            "Explicit compatible datum, tide and complete independence required"
        )
    train, train_evidence, train_strata = _rows(training_rows)
    held, _, _ = _rows(held_out_rows)
    withheld = _declared(withheld_strata)
    if not withheld or withheld & train_strata:
        raise ValueError("Withheld strata overlap training")
    if prior_training is None:
        raise ValueError("Missing prior training lineage")
    all_training = train_evidence | _declared(prior_training)
    train_ok, train_reasons = _height_eligibility(
        train, training=(), withheld_strata=train_strata, training_complete=True
    )
    held_ok, held_reasons = _height_eligibility(
        held, training=all_training, withheld_strata=withheld, training_complete=True
    )
    if not train_ok.all() or not held_ok.all():
        raise ValueError(f"Ineligible benchmark: {train_reasons}, {held_reasons}")
    if len(train) < 2:
        raise ValueError("Insufficient training support for offset and redundancy")
    training_ids = tuple(row[0] for row in train)
    held_ids = tuple(row[0] for row in held)
    y = _residual(training_observation, training_prediction, training_ids, conventions)
    z = _residual(held_out_observation, held_out_prediction, held_ids, conventions)
    fit = analysis.adjust_linear(
        np.ones((len(train), 1)),
        y.nominal.m_as(u.m),
        y.covariance(y).m_as(u.m**2),
    )
    if fit.rank != 1 or fit.degrees_of_freedom < 1:
        raise ValueError("Insufficient offset rank or training redundancy")
    shift = propagate(fit.parameters * u.m, (y, fit.gain))[0]
    return _HeldOutBias(
        offset_id,
        conventions,
        shift,
        fit.gain.copy(),
        ObservationVector(training_ids, y),
        ObservationVector(training_ids, y - shift),
        ObservationVector(held_ids, z),
        ObservationVector(held_ids, z - shift),
    )
