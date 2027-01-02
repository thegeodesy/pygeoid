"""Average a deterministic glacial rate over actual observing arcs."""

from collections.abc import Mapping, Set
from dataclasses import replace
from datetime import timedelta
from math import fsum
from numbers import Real

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in
from thegeodesy.numerics import Harmonics, harmonic_size

from ._glacial_trend import _glacial_trend
from ._model import GravityModel
from ._rate_reference import _civil, _days


def _glacial_interval(
    rows,
    cosine_rate,
    sine_rate,
    *,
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
    """Subtract the duration-mean linear correction, retaining its provenance.

    Parameters
    ----------
    rows : iterable
        (ID, model or None, start, end, arcs, prior correction IDs).
        Each arc is (ID, start, end) within the solution envelope and the
        correction validity window. Arcs have uniform exposure per unit
        civil time and may touch but not overlap. A gap has no arcs/history.
    cosine_rate, sine_rate : quantity
        Canonical signed coefficient rates with inverse-time units.
    reference, window : datetime, pair of datetime
        Original correction origin and half-open validity interval.
    year_days : float
        Explicit days per year for the elapsed-years diagnostic only.
    date_convention : str
        'civil-naive', with 86400 seconds per civil day.
    frame, body, gm, radius, tide_system : object
        Explicit model conventions, matched without transformation.
    identity : str
        Correction identity. Reapplication is refused.

    Returns
    -------
    corrected, audit : tuple
        Monthly (ID, corrected model or None, start, end) rows and matching
        (ID, audit or None) rows. Audit retains named arcs, duration
        weights and elapsed days, origin, sign and ordered history.
        Uncertainty is unchanged; no stochastic rate model is inferred.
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
        raise ValueError("Invalid correction convention or identity")
    corrected, audit, envelopes = [], [], {}
    rates = tuple(magnitude_in(rate, u.day**-1) for rate in (cosine_rate, sine_rate))
    if any(
        np.ma.is_masked(r)
        or np.asarray(r).dtype.kind not in "fiu"
        or not np.isfinite(r).all()
        for r in rates
    ):
        raise ValueError("Invalid coefficient rate")
    Harmonics(*rates)
    for key, model, lo, hi, arcs, prior in rows:
        if key in envelopes or not all(_civil(t) for t in (lo, hi)) or lo >= hi:
            raise ValueError("Invalid monthly envelope")
        envelopes[key] = lo, hi
        if isinstance(prior, (str, bytes, Mapping, Set)) or prior is None:
            raise ValueError("Expected ordered correction history")
        history = tuple(prior)
        arcs = tuple(arcs)
        if model is None:
            if arcs or history:
                raise ValueError("Gap cannot have arcs or correction history")
            corrected.append((key, None, lo, hi))
            audit.append((key, None))
            continue
        if (
            not isinstance(model, GravityModel)
            or any(not isinstance(k, str) or not k.strip() for k in history)
            or len(set(history)) != len(history)
            or identity in history
            or any(k.startswith("Glacial subtraction ") for k in history)
            or (
                model.source is not None
                and any(
                    n.startswith("Glacial subtraction ") for n in model.source.notes
                )
            )
        ):
            raise ValueError("Invalid model or already applied glacial correction")
        if not arcs or len({a[0] for a in arcs}) != len(arcs):
            raise ValueError("Expected unique observed arcs")
        for label, start, end in arcs:
            if (
                not isinstance(label, str)
                or not label.strip()
                or not all(_civil(t) for t in (start, end))
                or not lo <= start < end <= hi
                or not bounds[0] <= start < end <= bounds[1]
            ):
                raise ValueError("Invalid observed arc")
        ordered = sorted((a, b) for _, a, b in arcs)
        if any(a[1] > b[0] for a, b in zip(ordered, ordered[1:])):
            raise ValueError("Overlapping observed arcs")
        duration = tuple(_days(b, a) for _, a, b in arcs)
        coverage = fsum(duration)
        weights = tuple(d / coverage for d in duration)
        anchor = ordered[0][0]
        offset = fsum(
            w * (_days(a, anchor) + d / 2)
            for w, (_, a, _), d in zip(weights, arcs, duration, strict=True)
        )
        elapsed = _days(anchor, reference) + offset
        for r, values in zip(
            rates, (model.coefficients.cosine, model.coefficients.sine), strict=True
        ):
            if np.shape(r) != values.shape or (
                model.first_degree
                and np.any(r[: harmonic_size(model.first_degree - 1)])
            ):
                raise ValueError("Invalid signed glacial rate support")
        # Reuse the existing glacial operation, then account for the fractional
        # microsecond lost by the datetime representation of the centroid.
        epoch = anchor + timedelta(days=offset)
        if epoch >= bounds[1]:
            epoch = bounds[1] - timedelta(microseconds=1)
        result, history, _ = _glacial_trend(
            model,
            cosine_rate,
            sine_rate,
            epoch=epoch,
            prior=history,
            reference=reference,
            window=bounds,
            year_days=year_days,
            frame=frame,
            body=body,
            gm=gm,
            radius=radius,
            tide_system=tide_system,
            identity=identity,
        )
        remainder = offset - _days(epoch, anchor)
        with np.errstate(over="raise", invalid="raise"):
            result = replace(
                result,
                coefficients=Harmonics(
                    result.coefficients.cosine - remainder * rates[0],
                    result.coefficients.sine - remainder * rates[1],
                ),
            )
        if result.source is not None:
            result = replace(
                result,
                source=replace(
                    result.source,
                    notes=(*result.source.notes, f"Glacial subtraction {identity}"),
                ),
            )
        corrected.append((key, result, lo, hi))
        audit.append(
            (
                key,
                dict(
                    arcs=arcs,
                    weights=weights,
                    coverage_days=coverage,
                    reference=reference,
                    window=bounds,
                    epoch_anchor=anchor,
                    epoch_offset_days=offset,
                    elapsed_days=elapsed,
                    elapsed_years=elapsed / year_days,
                    date_convention=date_convention,
                    year_days=year_days,
                    sign="subtract",
                    history=history,
                    source=result.source,
                ),
            )
        )
    ordered = sorted(envelopes.values())
    if any(a[1] > b[0] for a, b in zip(ordered, ordered[1:])):
        raise ValueError("Overlapping monthly envelopes")
    return tuple(corrected), tuple(audit)
