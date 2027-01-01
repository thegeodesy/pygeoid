"""Re-reference a deterministic linear glacial correction."""

from collections.abc import Mapping, Set
from dataclasses import replace
from datetime import datetime, timedelta
from math import fsum
from numbers import Real
from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in
from thegeodesy.numerics import Harmonics, harmonic_size

from ._model import GravityModel
from ._reference_period import _reference_period


class _RateReference(NamedTuple):
    monthly: tuple
    mean_epoch: datetime
    epoch_anchor: datetime
    epoch_offset_days: float
    elapsed_years: float
    excluded: tuple
    windows: tuple
    histories: tuple
    identity: str
    origin: datetime
    year_days: float
    date_convention: str


def _civil(value):
    return isinstance(value, datetime) and value.tzinfo is None and not value.fold


def _days(a, b):
    return (a - b).total_seconds() / 86400


def _rate_reference(
    rows,
    cosine_rate,
    sine_rate,
    *,
    start,
    end,
    weighting,
    gap_policy,
    reference,
    window,
    year_days,
    date_convention,
    frame,
    body,
    gm,
    radius,
    tide_system,
    identity,
):
    """Centre a linear glacial subtraction on actual weighted monthly epochs.

    Rows are (ID, model or None, window start, window end, epoch or None,
    prior correction IDs). Use the actual representative civil date of
    each live solution, not the midpoint of its nominal month or clipped
    baseline interval. The existing reference-period helper selects the
    actual weights and handles clipped windows, gaps and outside months.
    Inputs may already contain other corrections (e.g. a pinned C20
    replacement), but a second glacial subtraction is refused.

    Rates are canonical dimensionless coefficient changes with inverse-time
    units. date_convention must be 'civil-naive': differences use datetime
    civil days of 86400 seconds, no UTC/TT or leap-second interpretation.
    year_days specifies only the elapsed-years diagnostic, not a conversion
    that overrides the supplied rate units. The validity window is
    half-open. Supplied epochs must also lie in their actual monthly windows.

    Return the existing monthly result layout with corrected reference
    and anomalies, weighted mean epoch (display rounded to datetime
    microseconds), anchor and mean offset in days used for calculations,
    weighted elapsed years from the original correction origin, excluded
    IDs, clipped actual windows and ordered correction histories. Missing
    months stay missing; outside live months are corrected but do not
    contribute to the baseline. No source covariance is inferred.
    """
    bounds = tuple(window)
    if (
        date_convention != "civil-naive"
        or len(bounds) != 2
        or not all(_civil(t) for t in (reference, *bounds))
        or bounds[0] >= bounds[1]
        or not isinstance(year_days, Real)
        or isinstance(year_days, (bool, np.bool_))
        or not np.isfinite(year_days)
        or year_days <= 0
        or not isinstance(identity, str)
        or not identity.strip()
        or frame is None
        or tide_system is None
    ):
        raise ValueError("Invalid correction date or identity convention")

    records = []
    epochs = {}
    histories = []
    for key, model, lo, hi, epoch, prior in rows:
        if isinstance(prior, (str, bytes, Mapping, Set)) or prior is None:
            raise ValueError("Expected explicit ordered correction history")
        history = tuple(prior)
        if (
            not _civil(lo)
            or not _civil(hi)
            or lo >= hi
            or key in epochs
            or any(not isinstance(k, str) or not k.strip() for k in history)
            or len(set(history)) != len(history)
            or identity in history
            or any(k.startswith("Glacial subtraction ") for k in history)
        ):
            raise ValueError("Invalid monthly windows, identity or prior correction")
        epochs[key] = epoch
        records.append((key, model, lo, hi))
        if model is None:
            if epoch is not None or history:
                raise ValueError("Gap cannot have an epoch or correction history")
            histories.append((key, None))
            continue
        if (
            not isinstance(model, GravityModel)
            or (model.frame, model.body, model.gm, model.radius, model.tide_system)
            != (frame, body, gm, radius, tide_system)
            or not _civil(epoch)
            or not lo <= epoch < hi
            or not bounds[0] <= epoch < bounds[1]
        ):
            raise ValueError("Invalid monthly epoch or field convention")
        if model.source is not None and any(
            n.startswith("Glacial subtraction ") for n in model.source.notes
        ):
            raise ValueError("Glacial correction already applied")
        histories.append((key, (*history, identity)))
    ordered = sorted((lo, hi) for _, _, lo, hi in records)
    if any(a[1] > b[0] for a, b in zip(ordered, ordered[1:])):
        raise ValueError("Overlapping monthly support")
    monthly, excluded, windows = _reference_period(
        records,
        start=start,
        end=end,
        weighting=weighting,
        gap_policy=gap_policy,
    )
    live, weights, ref, diffs, signed = monthly
    rates = []
    for rate, values in zip(
        (cosine_rate, sine_rate),
        (ref.coefficients.cosine, ref.coefficients.sine),
        strict=True,
    ):
        r = magnitude_in(rate, u.day**-1)
        if (
            np.ma.is_masked(r)
            or np.asarray(r).dtype.kind not in "fiu"
            or np.shape(r) != values.shape
            or not np.isfinite(r).all()
            or (ref.first_degree and np.any(r[: harmonic_size(ref.first_degree - 1)]))
        ):
            raise ValueError("Invalid signed glacial rate support")
        rates.append(np.asarray(r, dtype=float))
    # A rate is itself a canonical harmonic direction, even at zero elapsed
    # time. Validate forbidden sine order zero before multiplication.
    Harmonics(*rates)
    anchor = next(epochs[k] for k, w in zip(live, weights, strict=True) if w > 0)
    offset = fsum(
        float(w) * _days(epochs[k], anchor) for k, w in zip(live, weights, strict=True)
    )
    elapsed = _days(anchor, reference) + offset

    def corrected(model, days):
        with np.errstate(over="raise", invalid="raise"):
            coefficients = Harmonics(
                *(
                    v - days * r
                    for v, r in zip(
                        (model.coefficients.cosine, model.coefficients.sine),
                        rates,
                        strict=True,
                    )
                )
            )
        return replace(model, coefficients=coefficients)

    corrected_monthly = (
        live,
        weights,
        corrected(ref, elapsed),
        tuple(
            (
                key,
                None
                if model is None
                else corrected(model, _days(epochs[key], anchor) - offset),
            )
            for key, model in diffs
        ),
        signed,
    )
    return _RateReference(
        corrected_monthly,
        anchor + timedelta(days=offset),
        anchor,
        offset,
        elapsed / year_days,
        excluded,
        windows,
        tuple(histories),
        identity,
        reference,
        float(year_days),
        date_convention,
    )
