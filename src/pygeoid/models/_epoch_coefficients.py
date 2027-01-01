"""Assemble an explicit packed epoch from selected coefficient windows."""

from dataclasses import replace
from typing import NamedTuple

import numpy as np
from thegeodesy.numerics import Harmonics, harmonic_size

from ._model import GravityModel, ModelSource
from ._temporal_factors import _temporal_sum, _years


def _instant_year(value):
    t = _years(value)
    if t.ndim or not np.isfinite(t):
        raise ValueError("Expected a finite scalar year")
    return float(t)


def _epoch_coefficients(degree, entries, *, year, convention):
    """Each packed entry contains (start, end, base, terms) windows.

    None endpoints denote an explicitly static entry. Years must already
    use the caller's declared convention.
    """
    if (
        not isinstance(convention, str)
        or not convention.strip()
        or type(degree) is not int
        or not 0 <= degree <= 2190
    ):
        raise ValueError("Invalid epoch declaration")

    year = _instant_year(year)
    c, s, responses = [], [], []
    for windows in entries:
        selected = []
        spans = []
        for lo, hi, base, terms in windows:
            if lo is None and hi is None:
                lo, hi = -np.inf, np.inf
            else:
                lo, hi = _instant_year(lo), _instant_year(hi)
            if lo >= hi:
                raise ValueError("Invalid coefficient window")
            spans.append((lo, hi))
            if lo <= year < hi:
                selected.append((base, terms))
        spans.sort()
        if any(x[1] > y[0] for x, y in zip(spans, spans[1:])):
            raise ValueError("Overlapping coefficient windows")
        if len(selected) != 1:
            raise ValueError("Missing or ambiguous coefficient window")
        value, weights = _temporal_sum(*selected[0], year=year)
        c.append(value[0])
        s.append(value[1])
        responses.append(weights)
    if len(c) != harmonic_size(degree):
        raise ValueError("Incomplete packed support")
    return Harmonics(c, s), tuple(responses)


class _EpochModel(NamedTuple):
    model: GravityModel
    year: float
    convention: str
    static_support: tuple[int, ...]
    variable_support: tuple[int, ...]
    responses: tuple


def _epoch_model(
    degree,
    entries,
    *,
    year,
    convention,
    name,
    body,
    frame,
    gm,
    radius,
    tide_system,
    source,
):
    """Construct a nominal model from explicitly labelled coefficient windows.

    Each window is (start, end, (base_id, C/S pair), labelled_terms).
    Each labelled term is (identity, (kind, C/S pair, origin, period)).
    Endpoints and origins are already resolved numerical years. Static
    windows have both endpoints None and no temporal terms. Support is
    reported as packed indices; each response row contains the selected
    base identity (weight one), followed by term identities and signed
    factors in source order. No static or temporal sigma is propagated.
    """
    if not isinstance(source, ModelSource):
        raise TypeError("Expected explicit model source")
    year = _instant_year(year)
    support, identities = [], []

    def unlabelled():
        for index, windows in enumerate(entries):
            if index >= harmonic_size(degree):
                raise ValueError("Excess packed support")
            packed = []
            for lo, hi, (base_id, base), terms in windows:
                labels, values = [base_id], []
                for identity, term in terms:
                    labels.append(identity)
                    values.append(term)
                if any(
                    not isinstance(label, str) or not label.strip() for label in labels
                ):
                    raise ValueError("Expected nonempty term identities")
                if len(set(labels)) != len(labels):
                    raise ValueError("Repeated term identity in coefficient window")
                static = lo is None and hi is None
                if static:
                    if values:
                        raise ValueError("Static coefficient has temporal terms")
                    selected = True
                else:
                    selected = _instant_year(lo) <= year < _instant_year(hi)
                if selected:
                    support.append((index, static))
                    identities.append(tuple(labels))
                packed.append((lo, hi, base, values))
            yield packed

    coefficients, factors = _epoch_coefficients(
        degree, unlabelled(), year=year, convention=convention
    )
    responses = tuple(
        tuple(zip(labels, (1.0, *weights), strict=True))
        for labels, weights in zip(identities, factors, strict=True)
    )
    model = GravityModel(
        name=name,
        body=body,
        frame=frame,
        gm=gm,
        radius=radius,
        tide_system=tide_system,
        coefficients=coefficients,
        source=replace(
            source,
            notes=(
                *source.notes,
                f"Resolved epoch {year!r} ({convention})",
                "Epoch coefficient uncertainties not propagated",
            ),
        ),
    )
    return _EpochModel(
        model,
        year,
        convention,
        tuple(i for i, static in support if static),
        tuple(i for i, static in support if not static),
        responses,
    )
