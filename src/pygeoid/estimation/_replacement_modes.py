"""Signed monthly coefficient responses through an audited C20 substitution."""

from collections.abc import Mapping
from datetime import datetime
from numbers import Real
from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in
from thegeodesy.numerics import Harmonics, harmonic_index, harmonic_size

from pygeoid.models import GravityModel, ModelSource
from pygeoid.models._low_degree import _valid_month


class _ReplacementResponse(NamedTuple):
    sources: tuple
    rows: tuple
    release: str
    provenance: tuple


def _audit_days(evidence, month, original, replacement, marker):
    """Match the supplied dates and correction order to the nominal audit."""
    epoch = evidence.get("epoch")
    reference = evidence.get("reference")
    window = evidence.get("glacial_window")
    year_days = evidence.get("year_days")
    start, end = evidence["monthly_window"]
    if (
        not isinstance(window, tuple)
        or len(window) != 2
        or any(
            not isinstance(t, datetime) or t.tzinfo is not None or t.fold
            for t in (epoch, reference, start, end, *window)
        )
        or not start <= epoch < end
        or (epoch.year, epoch.month) != month
        or not window[0] <= epoch < window[1]
        or not isinstance(year_days, Real)
        or isinstance(year_days, (bool, np.bool_))
        or not np.isfinite(year_days)
        or year_days <= 0
    ):
        raise ValueError("Incompatible monthly or glacial audit dates")
    days = (epoch - reference).total_seconds() / 86400
    if evidence.get("elapsed_years") != days / year_days:
        raise ValueError("Inconsistent glacial elapsed years")

    # Both orders are meaningful, but only one matches the actual
    # sequence of corrections on the nominal model.
    history = evidence.get("history")
    order = evidence.get("order")
    if (
        not isinstance(history, tuple)
        or not history
        or any(not isinstance(k, str) or not k.strip() for k in history)
        or order not in (("c20", "glacial"), ("glacial", "c20"))
    ):
        raise ValueError("Invalid correction order or history")
    identity = f"{replacement.file} SHA256 {replacement.sha256}"
    if replacement.member is not None:
        identity += f" member {replacement.member!r}"
    notes = {
        "c20": (
            marker + identity,
            *(f"C20 source note {n}" for n in replacement.notes),
        ),
        "glacial": (f"Glacial subtraction {history[-1]}",),
    }
    expected = (*original.notes, *notes[order[0]], *notes[order[1]])
    if evidence["source"].notes != expected:
        raise ValueError("Correction order or provenance disagrees with model")
    return days


def _replacement_modes(
    corrected,
    audit,
    native,
    external,
    *,
    sources,
    release,
    required_months,
    glacial_rates,
):
    """Propagate aligned source modes through the nominal correction audit.

    Parameters
    ----------
    corrected, audit : sequence
        The two results of the existing _correct_months operation.
    native : mapping
        Month to (original ModelSource, source-to-Harmonics mapping), or None
        for a gap. Responses are dimensionless, fully normalised coefficients.
    external : mapping
        Month to (replacement ModelSource, release, source-to-float mapping)
        or None for a gap. Scalars are signed dimensionless C20 responses.
    sources : sequence of str
        Unique source labels, common across all dates and corrections.
        Supply explicit zero responses where a source has no influence.
    release : str
        Exact selected release; must agree with the nominal substitution.
    required_months : sequence
        Dates that must have live replacement coverage.
    glacial_rates : mapping
        Source to (cosine, sine) coefficient rate quantities per time.
        A common signed rate mode is subtracted at each actual epoch.

    Returns
    -------
    _ReplacementResponse
        Ordered source labels and rows (month, order, source mapping).
        Gap rows have None order and modes. Same-labelled perturbations
        add algebraically; no independent covariance or unknown zeros are
        inferred, and the nominal models remain unchanged. Provenance contains
        (month, original ModelSource, replacement ModelSource) for each row.
    """
    corrected, audit = tuple(corrected), tuple(audit)
    if isinstance(sources, (str, bytes)) or np.ma.is_masked(sources):
        raise ValueError("Explicit source labels required")
    sources = tuple(sources)
    required = tuple(required_months)
    ids = tuple(row[0] for row in corrected)
    if (
        not ids
        or any(not _valid_month(k) for k in (*ids, *required))
        or len(set(ids)) != len(ids)
        or len(set(required)) != len(required)
        or tuple(k for k, _ in audit) != ids
        or not sources
        or any(not isinstance(k, str) or not k.strip() for k in sources)
        or len(set(sources)) != len(sources)
        or not isinstance(release, str)
        or not release.strip()
        or any(
            not isinstance(m, Mapping) or set(m) != set(ids) for m in (native, external)
        )
        or not isinstance(glacial_rates, Mapping)
        or set(glacial_rates) != set(sources)
    ):
        raise ValueError("Explicit matched month, release and source support required")
    if not set(required) <= {row[0] for row in corrected if row[1] is not None}:
        raise ValueError("Missing required monthly replacement coverage")

    def source_identity(source):
        if not isinstance(source, ModelSource):
            raise ValueError("Pinned ModelSource required")
        return source.file, source.sha256, source.member

    def checked_array(x, shape, first_degree):
        if (
            np.ma.is_masked(x)
            or hasattr(x, "units")
            or np.asarray(x).dtype.kind not in "fiu"
            or np.shape(x) != shape
            or not np.isfinite(x).all()
        ):
            raise ValueError("Invalid coefficient response")
        a = np.asarray(x, dtype=float)
        if first_degree and np.any(a[: harmonic_size(first_degree - 1)]):
            raise ValueError("Response below retained support")
        return a.copy()

    rows = []
    provenance = []
    for (month, model, start, end), (_, evidence) in zip(corrected, audit, strict=True):
        n, e = native[month], external[month]
        if model is None:
            if evidence is not None or n is not None or e is not None:
                raise ValueError("Gap cannot have response provenance")
            rows.append((month, None, None))
            provenance.append((month, None, None))
            continue
        if (
            not isinstance(model, GravityModel)
            or not model.first_degree <= 2 <= model.degree
            or not isinstance(evidence, Mapping)
            or evidence.get("source") != model.source
            or evidence.get("monthly_window") != (start, end)
            or not isinstance(n, tuple)
            or len(n) != 2
            or not isinstance(e, tuple)
            or len(e) != 3
        ):
            raise ValueError("Missing matched correction evidence")
        original, native_modes = n
        replacement, edition, external_modes = e
        marker = f"C20 substitution {month[0]:04d}-{month[1]:02d} {release}: "
        if (
            source_identity(original) != source_identity(model.source)
            or evidence.get("replacement") != replacement
            or not isinstance(replacement, ModelSource)
            or edition != release
            or any(
                not isinstance(m, Mapping) or set(m) != set(sources)
                for m in (native_modes, external_modes)
            )
        ):
            raise ValueError("Incompatible native or replacement provenance")
        elapsed = _audit_days(evidence, month, original, replacement, marker)
        order = evidence["order"]
        idx = harmonic_index(2, 0)
        modes = {}
        for source in sources:
            h = native_modes[source]
            value = external_modes[source]
            rate = glacial_rates[source]
            if (
                not isinstance(h, Harmonics)
                or not isinstance(value, Real)
                or isinstance(value, (bool, np.bool_))
                or not np.isfinite(value)
                or not isinstance(rate, tuple)
                or len(rate) != 2
            ):
                raise ValueError("Explicit finite source response required")
            shape = model.coefficients.cosine.shape
            c, s = (
                checked_array(x, shape, model.first_degree) for x in (h.cosine, h.sine)
            )
            dc, ds = (
                checked_array(magnitude_in(x, u.day**-1), shape, model.first_degree)
                for x in rate
            )
            # Validate rate harmonics, including absent sine order zero.
            Harmonics(dc, ds)
            for step in order:
                if step == "c20":
                    c[idx] = value
                else:
                    c -= elapsed * dc
                    s -= elapsed * ds
            if not np.isfinite(c).all() or not np.isfinite(s).all():
                raise ValueError("Unrepresentable corrected source response")
            modes[source] = Harmonics(c, s)
        rows.append((month, order, modes))
        provenance.append((month, original, replacement))
    return _ReplacementResponse(sources, tuple(rows), release, tuple(provenance))
