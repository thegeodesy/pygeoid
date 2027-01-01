"""Explicitly weighted monthly coefficient references and differences."""

from dataclasses import replace
from math import fsum
from numbers import Real

import numpy as np
from thegeodesy.numerics import Harmonics

from ._model import GravityModel


def _monthly_mean(rows, *, gap_policy, include_outside=False):
    """Rows are (unique ID, already aligned complete model or None, weight).

    With include_outside, zero-weight rows retain anomalies and signed
    responses but never contribute to the reference.
    """
    rows = tuple(rows)
    if any(
        key is None
        or (isinstance(key, str) and not key.strip())
        or (isinstance(key, (float, np.floating)) and not np.isfinite(key))
        for key, _, _ in rows
    ):
        raise ValueError("Expected explicit month identifiers")
    if gap_policy not in ("reject", "skip") or len({r[0] for r in rows}) != len(rows):
        raise ValueError("Explicit gap policy and distinct IDs required")
    if any(m is None for _, m, _ in rows) and gap_policy == "reject":
        raise ValueError("Missing month")
    if any(
        not isinstance(w, Real) or isinstance(w, bool) or np.ma.is_masked(w)
        for _, m, w in rows
        if m is not None
    ):
        raise ValueError("Expected real weights")
    live = [(key, m, float(w)) for key, m, w in rows if m is not None]
    if not live or any(
        not np.isfinite(w) or w < 0 or (not include_outside and w == 0)
        for _, _, w in live
    ):
        raise ValueError("Invalid weights")
    first = next((model for _, model, weight in live if weight > 0), None)
    if first is None:
        raise ValueError("No reference support")
    for _, m, _ in live:
        if (
            not isinstance(m, GravityModel)
            or any(
                getattr(m, attr) is None or getattr(m, attr) != getattr(first, attr)
                for attr in (
                    "body",
                    "frame",
                    "tide_system",
                    "gm",
                    "radius",
                    "degree",
                    "first_degree",
                )
            )
            or (m.source and any("omitted" in note.lower() for note in m.source.notes))
        ):
            raise ValueError("Expected aligned complete models")
    w = np.array([r[2] for r in live])
    active = w > 0
    w /= max(w)
    w /= fsum(w)
    if np.any(w[active] == 0):
        raise ValueError("Unrepresentable normalised weight")

    # Centre each coefficient about the value closest to zero in its
    # observed range. This preserves differences on a common background
    # and avoids subtracting a large offset for mixed-sign series.
    reference_weights = w[active]
    centres = []
    for name in ("cosine", "sine"):
        values = [getattr(m.coefficients, name) for _, m, weight in live if weight > 0]
        anchor = np.clip(0.0, np.minimum.reduce(values), np.maximum.reduce(values))
        offsets = np.array(
            [
                fsum(
                    (v - a) * q for v, q in zip(column, reference_weights, strict=True)
                )
                for a, column in zip(anchor, zip(*values, strict=True), strict=True)
            ]
        )
        centres.append((anchor, offsets))

    def anomaly(model):
        return Harmonics(
            *(
                (values - a) - offset
                for values, (a, offset) in zip(
                    (model.coefficients.cosine, model.coefficients.sine),
                    centres,
                    strict=True,
                )
            )
        )

    ref = replace(
        first,
        name="monthly reference",
        source=None,
        errors={},
        coefficients=Harmonics(*(a + offset for a, offset in centres)),
    )
    indices = {key: i for i, (key, _, _) in enumerate(live)}
    diffs = []
    signed = []
    for key, m, _ in rows:
        if m is None:
            diffs.append((key, None))
            signed.append(None)
            continue
        index = indices[key]
        q = -w.copy()
        q[index] = 0
        q[index] = -fsum(q)
        diffs.append(
            (
                key,
                replace(
                    m,
                    name="monthly anomaly",
                    source=None,
                    errors={},
                    coefficients=anomaly(m),
                ),
            )
        )
        signed.append(q)
    return tuple(r[0] for r in live), w, ref, tuple(diffs), tuple(signed)
