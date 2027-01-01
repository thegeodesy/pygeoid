"""Subtract an explicit dated harmonic glacial-rate correction."""

from collections.abc import Mapping
from dataclasses import replace
from datetime import datetime
from numbers import Real

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in
from thegeodesy.numerics import Harmonics

from ._low_degree import _replace_c20, _valid_month
from ._model import GravityModel


def _glacial_trend(
    model,
    cosine_rate,
    sine_rate,
    *,
    epoch,
    reference,
    window,
    year_days,
    frame,
    body,
    gm,
    radius,
    tide_system,
    identity,
    prior,
):
    """Rates are dimensionless per time; caller supplies year length in days."""
    if isinstance(prior, (str, bytes)):
        raise ValueError("Expected a sequence of correction identities")
    prior = tuple(prior)
    window = tuple(window)
    if (
        len(window) != 2
        or not isinstance(year_days, Real)
        or isinstance(year_days, bool)
        or not all(isinstance(k, str) and k.strip() for k in prior)
        or len(set(prior)) != len(prior)
        or tide_system is None
        or not isinstance(identity, str)
        or not identity.strip()
        or identity in prior
        or frame is None
        or (model.frame, model.body, model.gm, model.radius, model.tide_system)
        != (frame, body, gm, radius, tide_system)
        or not all(
            isinstance(x, datetime) and x.tzinfo is None and not x.fold
            for x in (epoch, reference, *window)
        )
        or not window[0] <= epoch < window[1]
        or not np.isfinite(year_days)
        or year_days <= 0
    ):
        raise ValueError("Invalid correction identity, convention or epoch")
    days = (epoch - reference).total_seconds() / 86400
    channels = []
    for values, rate in zip(
        (model.coefficients.cosine, model.coefficients.sine),
        (cosine_rate, sine_rate),
        strict=True,
    ):
        r = magnitude_in(rate, u.day**-1)
        if (
            np.ma.is_masked(r)
            or np.asarray(r).dtype.kind not in "fiu"
            or np.shape(r) != values.shape
            or not np.isfinite(r).all()
        ):
            raise ValueError("Invalid coefficient rate")
        channels.append(values - days * r)
    return (
        replace(model, coefficients=Harmonics(*channels)),
        (*prior, identity),
        days / year_days,
    )


def _correct_months(
    rows, cosine_rate, sine_rate, *, replacements, required_months, order, **trend
):
    """Return corrected monthly windows and correction audit before averaging.

    Rows are (month, model or None, start, end, epoch or None, prior).
    Replacements map live months to the explicit C20 substitution keyword
    arguments other than month. Trend keywords declare one shared glacial
    rate, reference and validity window, excluding epoch and prior.
    Use one release and disjoint monthly windows, including the explicit
    gaps. Gaps are retained unless required. This step performs no
    averaging or error propagation.
    """
    rows = tuple(rows)
    required = tuple(required_months)
    if (
        order not in (("c20", "glacial"), ("glacial", "c20"))
        or not isinstance(replacements, Mapping)
        or any(not _valid_month(k) for k in required)
        or len(set(required)) != len(required)
        or any(not _valid_month(row[0]) for row in rows)
        or len({row[0] for row in rows}) != len(rows)
    ):
        raise ValueError("Invalid correction order or month support")
    live = {month for month, model, *_ in rows if model is not None}
    if not set(required) <= live or set(replacements) != live:
        raise ValueError("Missing required month or matched C20 replacement")
    windows = tuple(trend["window"])
    trend = dict(trend, window=windows)
    corrected, audit = [], []
    convention = None
    coverage = {}
    for month, model, start, end, epoch, prior in rows:
        if (
            any(
                not isinstance(t, datetime) or t.tzinfo is not None or t.fold
                for t in (start, end)
            )
            or not start < end
        ):
            raise ValueError("Invalid monthly window")
        coverage[month] = start, end
        if model is None:
            if epoch is not None or tuple(prior):
                raise ValueError("Gap cannot have correction history")
            corrected.append((month, None, start, end))
            audit.append((month, None))
            continue
        if (
            not isinstance(model, GravityModel)
            or model.source is None
            or any("omitted" in note.lower() for note in model.source.notes)
            or not isinstance(epoch, datetime)
            or epoch.tzinfo is not None
            or epoch.fold
            or not start <= epoch < end
            or (epoch.year, epoch.month) != month
        ):
            raise ValueError("Invalid monthly epoch or source")
        signature = (
            model.body,
            model.frame,
            model.tide_system,
            model.gm,
            model.radius,
            model.first_degree,
            model.degree,
            replacements[month]["release"],
            frozenset(model.errors),
        )
        if convention is not None and convention != signature:
            raise ValueError("Incompatible monthly convention")
        convention = signature
        marker = f"Glacial subtraction {trend['identity']}"
        if any(note.startswith("Glacial subtraction ") for note in model.source.notes):
            raise ValueError("Glacial correction already applied")
        for step in order:
            if step == "c20":
                model = _replace_c20(model, month=month, **replacements[month])
            else:
                model, history, elapsed = _glacial_trend(
                    model, cosine_rate, sine_rate, epoch=epoch, prior=prior, **trend
                )
                model = replace(
                    model,
                    source=replace(model.source, notes=(*model.source.notes, marker)),
                )
        corrected.append((month, model, start, end))
        audit.append(
            (
                month,
                dict(
                    order=order,
                    monthly_window=(start, end),
                    epoch=epoch,
                    glacial_window=windows,
                    reference=trend["reference"],
                    year_days=trend["year_days"],
                    elapsed_years=elapsed,
                    history=history,
                    replacement=replacements[month]["correction_source"],
                    source=model.source,
                ),
            )
        )
    # Validate all windows, even those outside a later reference period.
    ordered = [coverage[month] for month in sorted(coverage)]
    if any(a[1] > b[0] for a, b in zip(ordered, ordered[1:])):
        raise ValueError("Overlapping or reversed monthly windows")
    return tuple(corrected), tuple(audit)
