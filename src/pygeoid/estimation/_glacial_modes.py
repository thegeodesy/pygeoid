"""Signed shared glacial-rate response after a monthly reference."""

from datetime import datetime
from math import fsum
from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in
from thegeodesy.numerics import Harmonics, harmonic_index, harmonic_size

from pygeoid.models._low_degree import _valid_month
from pygeoid.models._model import _label


class _GlacialResponse(NamedTuple):
    source: str
    reference: Harmonics
    raw: tuple
    residual: tuple
    order: tuple[str, str]


def _glacial_modes(
    monthly,
    epochs,
    cosine_rate,
    sine_rate,
    *,
    origin,
    window,
    source,
    replacement_ids,
    order=("c20", "glacial"),
):
    """Return responses to one shared rate source, not a nominal correction.

    Monthly is the reference result from the existing monthly mean.
    Epochs and replacement IDs map every month label to its actual civil
    epoch and pinned low-degree replacement identity (None if absent).
    Gap epochs and replacement identities must be None. Rate response
    arrays have inverse-time units for a unit source perturbation; the
    returned coefficients are dimensionless signed source responses.

    Match the nominal correction order in _correct_months. By default,
    subtract the glacial trend after any C20 replacement. The reverse
    order requires supplied C20 replacements for all live months and
    removes the glacial C20 response before reference subtraction.
    """
    _label(source)
    if order not in (("c20", "glacial"), ("glacial", "c20")):
        raise ValueError("Invalid correction order")
    live, weights, ref, diffs, _ = monthly
    ids = tuple(key for key, _ in diffs)
    if set(epochs) != set(ids) or set(replacement_ids) != set(ids):
        raise ValueError("Explicit epoch and replacement provenance required")
    bounds = tuple(window)
    if (
        len(bounds) != 2
        or any(
            type(x) is not datetime or x.tzinfo is not None or x.fold
            for x in (origin, *bounds)
        )
        or bounds[0] >= bounds[1]
    ):
        raise ValueError("Invalid civil origin or validity window")
    w = np.asarray(weights)
    if (
        np.ma.is_masked(weights)
        or hasattr(weights, "units")
        or w.dtype.kind not in "fiu"
        or w.shape != (len(live),)
        or np.any(w < 0)
        or not np.isfinite(w).all()
        or abs(fsum(w) - 1) > 4 * np.finfo(float).eps
        or tuple(key for key, model in diffs if model is not None) != tuple(live)
    ):
        raise ValueError("Invalid monthly reference weights")
    rates = []
    for rate, values in zip(
        (cosine_rate, sine_rate),
        (ref.coefficients.cosine, ref.coefficients.sine),
        strict=True,
    ):
        r = magnitude_in(rate, u.day**-1)
        if (
            np.ma.is_masked(r)
            or np.shape(r) != values.shape
            or np.asarray(r).dtype.kind not in "fiu"
            or not np.isfinite(r).all()
        ):
            raise ValueError("Invalid glacial rate response")
        if ref.first_degree and np.any(r[: harmonic_size(ref.first_degree - 1)]):
            raise ValueError("Response below retained degree support")
        rates.append(r)
    for key, model in diffs:
        t, replacement = epochs[key], replacement_ids[key]
        if model is None:
            if t is not None or replacement is not None:
                raise ValueError("Gap cannot have source response provenance")
        else:
            if (
                type(t) is not datetime
                or t.tzinfo is not None
                or t.fold
                or not bounds[0] <= t < bounds[1]
                or (_valid_month(key) and key != (t.year, t.month))
            ):
                raise ValueError("Invalid monthly epoch")
            if replacement is not None:
                _label(replacement)

    if order[-1] == "c20":
        if not ref.first_degree <= 2 <= ref.degree or any(
            replacement_ids[key] is None for key in live
        ):
            raise ValueError("Expected a C20 replacement for every observed month")
        rates[0] = rates[0].copy()
        rates[0][harmonic_index(2, 0)] = 0

    def days(t, base):
        return (t - base).total_seconds() / 86400

    def response(elapsed):
        return Harmonics(*(-elapsed * r for r in rates))

    # Centre in civil time before averaging to avoid losing an epoch
    # difference when the chosen rate origin is far from the reference.
    anchor = epochs[live[0]]
    offset = fsum(q * days(epochs[k], anchor) for k, q in zip(live, w, strict=True))
    reference = response(days(anchor, origin) + offset)
    raw, residual = [], []
    for key, model in diffs:
        replacement = replacement_ids[key]
        raw.append(
            (
                key,
                replacement,
                None if model is None else response(days(epochs[key], origin)),
            )
        )
        residual.append(
            (
                key,
                replacement,
                None if model is None else response(days(epochs[key], anchor) - offset),
            )
        )
    return _GlacialResponse(source, reference, tuple(raw), tuple(residual), order)
