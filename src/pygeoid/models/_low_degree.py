"""Explicitly matched monthly C20 substitution."""

from collections.abc import Mapping
from dataclasses import replace
from numbers import Real

import numpy as np
from thegeodesy import u
from thegeodesy.numerics import Harmonics, harmonic_index

from ._model import GravityModel, ModelSource, _constant, _label


def _valid_month(month):
    return (
        isinstance(month, tuple)
        and len(month) == 2
        and all(type(x) is int for x in month)
        and 1 <= month[0] <= 9999
        and 1 <= month[1] <= 12
    )


def _replace_c20(
    model,
    *,
    month,
    release,
    correction_month,
    correction_release,
    correction_source,
    value,
    errors,
    normalisation,
    tide_system,
    gm,
    radius,
):
    """Return a new static model after one explicitly matched replacement.

    Month and release are caller-verified exact identities; correction_source
    is a unique pinned ModelSource. Existing error channels require new
    C20 errors, as partial unknown errors cannot be represented.
    """
    if (
        not isinstance(model, GravityModel)
        or model.source is None
        or not isinstance(correction_source, ModelSource)
    ):
        raise ValueError("Require pinned model and correction sources")
    _label(release)
    _label(correction_release)
    if (
        not _valid_month(month)
        or not _valid_month(correction_month)
        or month != correction_month
        or release != correction_release
    ):
        raise ValueError("Incompatible monthly support or release")
    if (
        not model.first_degree <= 2 <= model.degree
        or normalisation != "fully_normalized"
        or model.tide_system is None
        or tide_system != model.tide_system
        or _constant(gm, u.m**3 / u.s**2) != model.gm
        or _constant(radius, u.m) != model.radius
    ):
        raise ValueError("Incompatible coefficient support or reference")
    marker = f"C20 substitution {month[0]:04d}-{month[1]:02d} {release}: "
    if any(note.startswith("C20 substitution ") for note in model.source.notes):
        raise ValueError("C20 already replaced")
    if not isinstance(value, Real) or isinstance(value, bool) or not np.isfinite(value):
        raise ValueError("Invalid replacement")
    if (
        not isinstance(errors, Mapping)
        or set(errors) != set(model.errors)
        or any(
            not isinstance(v, Real)
            or isinstance(v, bool)
            or not np.isfinite(v)
            or v < 0
            for v in errors.values()
        )
    ):
        raise ValueError("New errors required for all retained error channels")
    index = harmonic_index(2, 0)

    def change(series, v):
        c = series.cosine.copy()
        c[index] = v
        return Harmonics(c, series.sine)

    identity = f"{correction_source.file} SHA256 {correction_source.sha256}"
    if correction_source.member is not None:
        identity += f" member {correction_source.member!r}"
    source = replace(
        model.source,
        notes=(
            *model.source.notes,
            marker + identity,
            *(f"C20 source note {note}" for note in correction_source.notes),
        ),
    )
    return replace(
        model,
        coefficients=change(model.coefficients, value),
        errors={k: change(model.errors[k], v) for k, v in errors.items()},
        source=source,
    )
