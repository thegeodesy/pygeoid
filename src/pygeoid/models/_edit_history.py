"""Determine whether original source bytes still describe a static model."""

from typing import NamedTuple

import numpy as np

from ._model import GravityModel


class _ReplayEligibility(NamedTuple):
    eligible: bool
    reasons: tuple[str, ...]


def _series_equal(a, b):
    return np.array_equal(a.cosine, b.cosine) and np.array_equal(a.sine, b.sine)


def _normalisation(source):
    if source is None:
        return None
    notes = [
        x for x in source.notes if x.startswith(("Fully normalised", "Unnormalised"))
    ]
    return notes[0] if len(notes) == 1 else None


def _edit_history(
    original, current, *, original_normalisation=None, current_normalisation=None
):
    """Compare a verified decoded original against a proposed static field.

    Degree support, canonical coefficients, physical constants, separate
    error channels and model/source declarations are checked exactly.
    Normalisation labels describe the original source representation, not
    the canonical phase-free 4 pi coefficient basis of GravityModel.
    Supply explicit labels if unavailable in source notes. An unknown
    original source does not certify replay. This is not a file hash check:
    the caller must independently verify the original source bytes.
    """
    if not isinstance(original, GravityModel) or not isinstance(current, GravityModel):
        raise TypeError("Expected original and current static gravity models")
    for label in (original_normalisation, current_normalisation):
        if label is not None and (not isinstance(label, str) or not label.strip()):
            raise ValueError("Expected nonempty source normalisation")
    a, b = original, current
    reasons = []
    if a.source is None or b.source is None:
        reasons.append("missing source identity")
    elif a.source != b.source:
        reasons.append("source identity or provenance")
    n1 = (
        _normalisation(a.source)
        if original_normalisation is None
        else original_normalisation
    )
    n2 = (
        _normalisation(b.source)
        if current_normalisation is None
        else current_normalisation
    )
    if n1 != n2:
        reasons.append("source normalisation")
    if n1 is None or n2 is None:
        reasons.append("unknown source normalisation")
    for name in ("name", "body", "frame", "tide_system", "gm", "radius"):
        if getattr(a, name) != getattr(b, name):
            reasons.append(name)
    if (a.first_degree, a.degree) != (b.first_degree, b.degree):
        reasons.append("degree support")
    if not _series_equal(a.coefficients, b.coefficients):
        reasons.append("coefficients")
    for name in ("formal", "calibrated"):
        if (
            (name in a.errors) != (name in b.errors)
            or name in a.errors
            and not _series_equal(a.errors[name], b.errors[name])
        ):
            reasons.append(f"{name} errors")
    return _ReplayEligibility(not reasons, tuple(reasons))
