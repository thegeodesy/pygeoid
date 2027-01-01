"""Read-only lexical and decoded comparison of selected static GFC records."""

from array import array
from collections import Counter
from collections.abc import Mapping, Set
from decimal import Decimal
from math import isfinite
from pathlib import Path

from thegeodesy.numerics import harmonic_index

from ._coefficient_offsets import _line_offsets
from ._coefficient_stream import _coefficient_stream
from ._decimal_coefficients import _decimal_coefficient
from ._icgem import _ERRORS, _KEYS, _header, _integer, _lines
from ._model_input import _decode_model_snapshot
from ._record_index import _RecordIndex, _section_records


def _snapshot(path, member, omitted, support, limit):
    """Use one verified snapshot for decoded values and original lexemes."""
    with _coefficient_stream(
        path, member=member, source_limit=limit, content_limit=limit
    ) as (stream, source, content, selected):
        model = _decode_model_snapshot(
            stream, Path(path), source, content, selected, None, omitted
        )
        unnormalised = any(
            note.startswith("Unnormalised (declared)") for note in model.source.notes
        )
        stream.seek(0)
        header = _header(_lines(stream), unnormalised=unnormalised)
        names = ("coefficients", *_ERRORS[header["errors"]])
        stream.seek(0)
        offsets = array("Q", [0])
        for _, lo, hi in _line_offsets(stream, line_limit=65536):
            if lo != offsets[-1] or (len(offsets) + 1) * offsets.itemsize > 32 << 20:
                raise ValueError("Static lexical index budget exceeded")
            offsets.append(hi)
        index = _RecordIndex(stream, offsets, source, content, selected)
        rows, comments = {}, []
        width = 3 + 2 * len(names)
        for ordinal, section, key, record in _section_records(index):
            tokens = tuple(record.tokens())
            if not tokens:
                continue
            if section == "record" and key == b"gfc":
                term = tuple(_integer(t[0].decode("latin-1")) for t in tokens[1:3])
                if term in support:
                    rows[term] = tuple(t[0].decode("latin-1") for t in tokens[3:width])
                skip = width
            elif section == "header" and key.decode("latin-1") in _KEYS:
                skip = 2
            elif section in ("reset", "end"):
                skip = 1
            else:
                # Preserve unknown lines and preamble evidence as uninterpreted
                # text, not necessarily comments with an established grammar.
                skip = 0
            if len(tokens) > skip:
                comments.append(
                    (
                        ordinal,
                        section,
                        key,
                        record.raw[tokens[skip][1] - record.start :],
                    )
                )
        return dict(
            model=model,
            header=header,
            names=names,
            rows=rows,
            comments=tuple(comments),
            source_sha256=source,
            content_sha256=content,
            member=selected,
            omitted=tuple(omitted),
        )


def _coverage(snapshot, key):
    if key in snapshot["rows"]:
        return "present"
    if key[0] > snapshot["model"].degree:
        return "outside-degree"
    if key[0] in snapshot["omitted"]:
        return "declared-omitted"
    raise ValueError("Unexpected incomplete decoded support")


def _sample(snapshot, key, family, component):
    """Gather original token, decoded value and independent exact zero flag."""
    if key not in snapshot["rows"] or family not in snapshot["names"]:
        return None
    i = int(component == "S")
    k = snapshot["names"].index(family)
    token = snapshot["rows"][key][2 * k + i]
    # Reuse bounded exact decimal validation (D exponent accepted).
    _decimal_coefficient(token, error=family != "coefficients")
    exact = Decimal(token.replace("D", "e").replace("d", "e"))
    model = snapshot["model"]
    series = model.coefficients if family == "coefficients" else model.errors[family]
    vector = series.sine if i else series.cosine
    value = float(vector[harmonic_index(*key)])
    return token, value, exact.is_zero(), exact


def _comparison(left, right, coverage, family, key, component, same_norm):
    a, b = left, right
    status = "same"
    delta = None
    if coverage[0] != coverage[1]:
        status = "support-changed"
    elif a is None or b is None:
        status = "both-absent" if a is None and b is None else "error-family-changed"
    else:
        delta = abs(a[1] - b[1])
        if not isfinite(delta):
            raise ValueError("Unrepresentable decoded coefficient difference")
        if (
            family != "coefficients"
            and key[1] == 0
            and component == "S"
            and (a[3] or b[3])
            and a[3] != b[3]
        ):
            # The physical decoder intentionally omits inactive order-zero
            # sine errors. Their original exact magnitudes still matter.
            status = "inactive-error-changed"
        elif a[1].hex() != b[1].hex():
            status = "decoded-value-changed"
        elif a[2] != b[2]:
            status = "exact-zero-changed"
        elif not same_norm:
            status = "normalisation-converted"
        elif a[3] != b[3]:
            status = "rounded-decimal"
        elif a[0] != b[0]:
            status = "lexeme-changed"
    return status, delta


def _static_roundtrip(
    source,
    canonical,
    *,
    support,
    source_member=None,
    canonical_member=None,
    source_zero_degrees=(),
    canonical_zero_degrees=(),
    size_limit=16 << 20,
):
    """Compare two local static snapshots on explicit degree/order support.

    Parameters
    ----------
    source, canonical : path-like
        Original and intended canonical output (already produced by the
        caller). No file is written, and no canonical output is generated.
    support : iterable of (int, int)
        Ordered distinct (degree, order) records to inspect, within at least
        one decoded field's declared degree range.
    source_member, canonical_member : str, optional
        Exact ZIP member selection for each archive.
    source_zero_degrees, canonical_zero_degrees : iterable of int, optional
        Explicit whole-degree omissions supported by the existing decoder.
        Default refuses missing records. Omissions are not exact zeros in
        this comparison, even when the decoded model has zero-filled slots.
    size_limit : int, optional
        Separate enclosing and selected-content byte budget for each input;
        default 16 MiB for small diagnostic exports.

    Returns
    -------
    dict
        Source/output identities, effective and literal normalisation,
        scientific metadata changes, separate declared error families and
        omissions, lost uninterpreted/comment text, and ordered coefficient
        and error-channel comparisons. Each row lists original token,
        decoded binary64 value and exact decimal-zero flag (None when absent),
        coverage, absolute decoded difference and diagnostic status.

    Notes
    -----
    Use the existing static reader profile for both inputs; output must
    declare fully normalised convention. Compare decoded binary64 values
    exactly, not with a generic relative tolerance. Exact decimal differences
    that decode identically within the same normalisation are labelled
    rounded-decimal, not physical loss. Unnormalised source values are compared
    after the existing conversion, not by subtracting unlike raw coefficients.
    Original uninterpreted text is retained as bytes (including endings).
    Inactive order-zero sine error tokens are checked separately from their
    intentionally zeroed numerical values. A source omission or error family
    absent from the source must not be certified by an explicit output zero.
    """
    if isinstance(support, (str, bytes, Mapping, Set)):
        raise ValueError("Expected ordered declared coefficient support")
    support = tuple(tuple(key) for key in support)
    if (
        not support
        or any(
            len(key) != 2
            or any(type(v) is not int for v in key)
            or not 0 <= key[1] <= key[0] <= 2190
            for key in support
        )
        or len(set(support)) != len(support)
    ):
        raise ValueError("Invalid or repeated degree/order support")
    source = _snapshot(
        source, source_member, tuple(source_zero_degrees), set(support), size_limit
    )
    output = _snapshot(
        canonical,
        canonical_member,
        tuple(canonical_zero_degrees),
        set(support),
        size_limit,
    )
    if output["header"].get("norm") != "fully_normalized":
        raise ValueError("Canonical output must declare fully normalised coefficients")
    if any(
        key[0] > max(source["model"].degree, output["model"].degree) for key in support
    ):
        raise ValueError("Selected support outside both declarations")
    families = (
        "coefficients",
        *(
            k
            for k in ("calibrated", "formal")
            if k in source["names"] or k in output["names"]
        ),
    )
    same_norm = source["header"].get("norm", "fully_normalized") == "fully_normalized"
    comparisons = []
    for key in support:
        coverage = _coverage(source, key), _coverage(output, key)
        for family in families:
            for channel in ("C", "S"):
                a = _sample(source, key, family, channel)
                b = _sample(output, key, family, channel)
                status, delta = _comparison(
                    a, b, coverage, family, key, channel, same_norm
                )
                comparisons.append(
                    dict(
                        term=key,
                        family=family,
                        channel=channel,
                        coverage=coverage,
                        source=None if a is None else a[:3],
                        canonical=None if b is None else b[:3],
                        status=status,
                        absolute_difference=delta,
                    )
                )
    # Compare exact uninterpreted bytes by section/key, not line position,
    # preserving multiplicity even when canonicalisation reorders fields.
    # Line endings are lexical evidence, not a loss of comment content.
    left = Counter(
        (sec, key, raw.rstrip(b"\r\n")) for _, sec, key, raw in source["comments"]
    )
    right = Counter(
        (sec, key, raw.rstrip(b"\r\n")) for _, sec, key, raw in output["comments"]
    )
    metadata_changes = tuple(
        key
        for key in ("body", "name", "degree", "gm", "radius", "tide_system")
        if getattr(source["model"], key) != getattr(output["model"], key)
    )
    return dict(
        support=support,
        rows=tuple(comparisons),
        metadata_changes=metadata_changes,
        source_identity=(
            source["source_sha256"],
            source["content_sha256"],
            source["member"],
        ),
        canonical_identity=(
            output["source_sha256"],
            output["content_sha256"],
            output["member"],
        ),
        source_normalisation=source["header"].get("norm"),
        canonical_normalisation=output["header"]["norm"],
        source_error_families=source["names"][1:],
        canonical_error_families=output["names"][1:],
        source_omissions=source["omitted"],
        canonical_omissions=output["omitted"],
        source_comments=source["comments"],
        canonical_comments=output["comments"],
        lost_comments=tuple((left - right).elements()),
        added_comments=tuple((right - left).elements()),
    )
