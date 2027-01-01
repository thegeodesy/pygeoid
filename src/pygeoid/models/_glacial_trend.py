"""Subtract an explicit dated harmonic glacial-rate correction."""

from dataclasses import replace
from datetime import datetime
from numbers import Real

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in
from thegeodesy.numerics import Harmonics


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
