"""Joint covariance of selected coefficients after monthly C20 substitution."""

from collections.abc import Mapping, Set
from datetime import datetime

import numpy as np
from thegeodesy.numerics import Harmonics, harmonic_index, harmonic_size

from pygeoid.models import GravityModel
from pygeoid.models._low_degree import _replace_c20, _valid_month

from ._temporal_responses import _temporal_responses


def _ordered(values):
    if isinstance(values, (str, bytes, Mapping, Set)) or np.ma.is_masked(values):
        raise ValueError("Expected an ordered declaration")
    try:
        return tuple(values)
    except TypeError as exc:
        raise ValueError("Expected an ordered declaration") from exc


def _replacement_covariance(
    rows,
    native,
    replacements,
    external,
    *,
    source_ids,
    release,
    required_months,
    support,
    formal,
    calibrated,
    contrasts=None,
):
    """Apply existing matched C20 substitution to a joint response basis.

    Rows are ordered (month, model or None, start, end, epoch or None).
    Month IDs are (year, month); naive datetimes declare actual effective
    epochs and half-open windows, not inferred midpoints. Gaps have None
    native responses and no covariance rows. All live models must have
    common known body, frame, scale, permanent tide and degree support.

    Native maps every month to (original ModelSource, source-to-Harmonics)
    or None for a gap. Replacements is a subset of live months, with the
    existing _replace_c20 keyword arguments (except month) plus explicit
    body and frame. Every required month must be replaced. External maps
    exactly replaced months to (replacement ModelSource, release,
    source-to-signed-scalar). Both source maps explicitly cover source_ids,
    including known zero responses. Shared IDs denote the same parameter,
    not independent realisations. Responses are signed dimensionless
    4 pi normalised, phase-free coefficient changes per source unit.

    Support is a common ordered sequence of (packed index, 'C' or 'S')
    in the degree-major real coefficient basis. Sine order zero is a
    structural zero. Contrasts optionally map distinct output labels to
    sequences of ((month, index, channel), signed dimensionless weight)
    for these live selected rows. Repeated terms combine before covariance.

    Formal and calibrated are separate covariance matrices in source_ids
    order, in the declared source units. None means absent, NaN means
    unknown entry and zero explicitly known. Marginal errors on the nominal
    model do not imply source covariance. Returns a dictionary with joint
    response and covariance (dimensionless squared coefficients), ordered
    live row labels followed by contrasts, corrected monthly models and
    per-month (month, native source, replacement source or None) provenance.
    No position, height, time interpolation or field synthesis is performed.
    """
    rows = tuple(_ordered(row) for row in _ordered(rows))
    sources = _ordered(source_ids)
    required = _ordered(required_months)
    support = tuple(_ordered(item) for item in _ordered(support))
    if (
        not rows
        or any(len(row) != 5 or not _valid_month(row[0]) for row in rows)
        or len({row[0] for row in rows}) != len(rows)
        or not sources
        or any(not isinstance(s, str) or not s.strip() for s in sources)
        or len(set(sources)) != len(sources)
        or any(not _valid_month(m) for m in required)
        or len(set(required)) != len(required)
        or not isinstance(release, str)
        or not release.strip()
        or not all(isinstance(m, Mapping) for m in (native, external, replacements))
        or set(native) != {row[0] for row in rows}
        or set(external) != set(replacements)
        or not set(required) <= set(replacements)
        or not set(replacements) <= {row[0] for row in rows if row[1] is not None}
        or not support
        or any(
            len(item) != 2
            or type(item[0]) is not int
            or item[0] < 0
            or not isinstance(item[1], str)
            or item[1] not in ("C", "S")
            for item in support
        )
        or len(set(support)) != len(support)
    ):
        raise ValueError("Invalid month, source, release or coefficient support")
    if any(
        not isinstance(t, datetime) or t.tzinfo is not None or t.fold
        for _, _, start, end, _ in rows
        for t in (start, end)
    ) or any(start >= end for _, _, start, end, _ in rows):
        raise ValueError("Invalid monthly windows")
    windows = [(row[2], row[3]) for row in sorted(rows, key=lambda r: r[0])]
    if any(a[1] > b[0] for a, b in zip(windows, windows[1:])):
        raise ValueError("Overlapping or reversed monthly windows")

    def source_map(mapping):
        return isinstance(mapping, Mapping) and set(mapping) == set(sources)

    def scalar(x):
        if (
            hasattr(x, "units")
            or np.ma.is_masked(x)
            or np.asarray(x).dtype.kind not in "fiu"
            or np.ndim(x)
            or not np.isfinite(x)
        ):
            raise ValueError("Expected finite signed numerical response")
        return float(x)

    models, provenance, factors = [], [], {}
    signature = None
    c20 = harmonic_index(2, 0)
    for month, model, start, end, epoch in rows:
        n = native[month]
        if model is None:
            if epoch is not None or n is not None:
                raise ValueError("Gap cannot have epoch or responses")
            models.append((month, None, start, end, None))
            provenance.append((month, None, None))
            continue
        if (
            not isinstance(model, GravityModel)
            or model.source is None
            or model.frame is None
            or model.tide_system is None
            or any("omitted" in note.lower() for note in model.source.notes)
            or any(note.startswith("C20 substitution ") for note in model.source.notes)
            or not isinstance(epoch, datetime)
            or epoch.tzinfo is not None
            or epoch.fold
            or not start <= epoch < end
            or (epoch.year, epoch.month) != month
            or not isinstance(n, tuple)
            or len(n) != 2
            or n[0] != model.source
            or not source_map(n[1])
        ):
            raise ValueError("Missing matched native model or month convention")
        spec = (
            model.body,
            model.frame,
            model.tide_system,
            model.gm,
            model.radius,
            model.first_degree,
            model.degree,
        )
        if signature is not None and signature != spec:
            raise ValueError("Incompatible monthly reference or degree support")
        signature = spec
        first = harmonic_size(model.first_degree - 1) if model.first_degree else 0
        size = harmonic_size(model.degree)
        if any(not first <= i < size for i, _ in support):
            raise ValueError("Coefficient outside declared retained support")
        for h in n[1].values():
            if (
                not isinstance(h, Harmonics)
                or h.degree != model.degree
                or np.any(h.cosine[:first])
                or np.any(h.sine[:first])
            ):
                raise ValueError("Incompatible native response harmonics")
        updated, slr_source, slr = model, None, None
        if month in replacements:
            kw = replacements[month]
            e = external[month]
            if (
                not isinstance(kw, Mapping)
                or set(kw)
                != {
                    "release",
                    "correction_month",
                    "correction_release",
                    "correction_source",
                    "value",
                    "errors",
                    "normalisation",
                    "tide_system",
                    "gm",
                    "radius",
                    "body",
                    "frame",
                }
                or kw.get("release") != release
                or kw.get("body") != model.body
                or kw.get("frame") != model.frame
                or not isinstance(e, tuple)
                or len(e) != 3
                or e[0] != kw.get("correction_source")
                or e[1] != release
                or not source_map(e[2])
            ):
                raise ValueError("Incompatible replacement provenance or reference")
            slr_source = e[0]
            slr = {s: scalar(e[2][s]) for s in sources}
            updated = _replace_c20(
                model,
                month=month,
                **{k: v for k, v in kw.items() if k not in ("body", "frame")},
            )
        for index, channel in support:
            if (index, channel) == (c20, "C") and slr is not None:
                factors[month, index, channel] = tuple(slr.items())
            else:
                factors[month, index, channel] = tuple(
                    (s, getattr(n[1][s], "cosine" if channel == "C" else "sine")[index])
                    for s in sources
                )
        models.append((month, updated, start, end, epoch))
        provenance.append((month, model.source, slr_source))
    if contrasts is not None:
        if not isinstance(contrasts, Mapping):
            raise ValueError("Expected labelled contrasts")
        base = dict(factors)
        for label, terms in contrasts.items():
            if label in factors:
                raise ValueError("Repeated output label")
            combined = []
            for row, weight in _ordered(terms):
                if row not in base:
                    raise ValueError("Contrast must select a live coefficient row")
                w = scalar(weight)
                combined.extend((s, w * v) for s, v in base[row])
            if not combined:
                raise ValueError("Expected explicit contrast terms")
            factors[label] = tuple(combined)
    return _temporal_responses(
        factors, source_ids=sources, formal=formal, calibrated=calibrated
    ) | dict(models=tuple(models), provenance=tuple(provenance), support=support)
