"""Verify canonical temporal exports with independent source snapshots."""

from datetime import datetime
from io import BytesIO
from typing import NamedTuple

from pygeoid.models._temporal_factors import _civil_elapsed, _temporal_sum

from ._icgem import _ERRORS, _KEYS, _header, _lines
from ._record_index import _RecordIndex
from ._temporal_source import _temporal_source


class _CoefficientSnapshot(NamedTuple):
    coefficient: tuple[int, int]
    window: tuple[str, str] | None
    value: tuple[float, float]
    responses: tuple[tuple[str, str | None, float], ...]


class _EpochComparison(NamedTuple):
    epoch: datetime
    original: tuple[_CoefficientSnapshot, ...]
    exported: tuple[_CoefficientSnapshot, ...]


class _Roundtrip(NamedTuple):
    source: tuple[str, str, str | None]
    export: tuple[str, str, str | None]
    static_support: tuple[tuple[int, int], ...]
    variable_support: tuple[tuple[int, int], ...]
    errors: str
    convention: str
    endpoint: str
    snapshots: tuple[_EpochComparison, ...]


_KINDS = {"trnd": "linear", "asin": "sine", "acos": "cosine"}


def _identity(index):
    return index.source_digest, index.content_digest, index.member


def _check_fields(a, b, width, tail):
    # The canonical writer preserves required lexemes, and emits no
    # trailing comments. Source comments are not coefficient fields.
    if len(b) != width + tail:
        raise ValueError("Noncanonical record field count")
    if a[:3] != b[:3]:
        raise ValueError("Coefficient identity lexemes changed")
    if a[5:width] != b[5:width]:
        raise ValueError("Coefficient error columns changed")
    if a[3:5] != b[3:5]:
        raise ValueError("Coefficient amplitude lexemes changed")
    if a[width : width + tail] != b[width : width + tail]:
        raise ValueError("Coefficient validity, origin or period changed")


def _check_records(static, temporal, other_static, other_temporal, width):
    if static.keys() != other_static.keys() or temporal.keys() != other_temporal.keys():
        raise ValueError("Static or changing coefficient support changed")
    for ident, (_, raw, _) in static.items():
        _check_fields(raw, other_static[ident][1], width, 0)
    for ident, windows in temporal.items():
        other = other_temporal[ident]
        if tuple(span for span, _ in windows) != tuple(span for span, _ in other):
            raise ValueError("Coefficient validity windows or origins changed")
        for (_, terms), (_, export_terms) in zip(windows, other, strict=True):
            if terms.keys() != export_terms.keys():
                raise ValueError("Temporal term kind or period changed")
            for key, term in terms.items():
                _check_fields(
                    term["raw"],
                    export_terms[key]["raw"],
                    width,
                    2 + (key[1] is not None),
                )


def _snapshot(static, temporal, epoch, *, convention):
    result = [
        _CoefficientSnapshot(ident, None, entry[2][:2], (("gfc", None, 1.0),))
        for ident, entry in static.items()
    ]
    for ident, windows in temporal.items():
        selected = []
        for span, terms in windows:
            base = terms["gfct", None]
            start, end = (t.civil for t in base["window"])
            if start <= epoch < end:
                selected.append((span, base, terms))
        if len(selected) != 1:
            raise ValueError(f"Missing or ambiguous epoch coverage for {ident}")
        span, base, terms = selected[0]
        # Select in exact civil time first and use local elapsed years,
        # never subtract distant rounded decimal epoch years.
        origin = base["origin"].civil
        year = float(_civil_elapsed(epoch, origin, convention=convention))
        labels, contributions = [], []
        for key in sorted(terms):
            if key == ("gfct", None):
                continue
            term = terms[key]
            labels.append((key[0], term["raw_period"]))
            offset = _civil_elapsed(term["origin"].civil, origin, convention=convention)
            contributions.append(
                (_KINDS[key[0]], term["values"][:2], float(offset), term["period"])
            )
        value, factors = _temporal_sum(base["values"][:2], contributions, year=year)
        responses = (("gfct", None, 1.0),) + tuple(
            (kind, period, float(weight))
            for (kind, period), weight in zip(labels, factors, strict=True)
        )
        result.append(
            _CoefficientSnapshot(ident, span, tuple(map(float, value)), responses)
        )
    return tuple(sorted(result, key=lambda t: t.coefficient))


def _temporal_roundtrip(original, exported, *, epochs, convention, endpoint):
    r"""Verify canonical interval export at explicit civil epoch probes.

    Parameters
    ----------
    original, exported : _RecordIndex
        Open verified original and canonical output member indices.
        Both must declare ICGEM 2.0; legacy temporal origins and validity
        are not resolved here.
    epochs : iterable of datetime.datetime
        Nonempty sequence of explicit naive Gregorian civil instants,
        in caller order. Every present temporal coefficient must have
        a unique active window at each probe.
    convention : {'gregorian-julian-year'}
        Explicit elapsed year convention of the existing temporal kernels.
        No physical time scale is inferred.
    endpoint : {'half-open'}
        Left-inclusive, right-exclusive validity ownership, as in the
        existing source reader.

    Returns
    -------
    _Roundtrip
        Both verified source/member identities, static and variable
        support, retained error declaration and per-probe comparisons of
        coefficient C/S pairs and signed amplitude responses.

    Notes
    -----
    The canonical writer promises to preserve required record lexemes,
    not source whitespace or header order. Check effective declarations,
    coefficient identities, origins/windows, periods and required numeric
    lexemes exactly, including separate formal and calibrated columns.
    The independent indexed reader and existing temporal summation
    kernels evaluate both sides in the unchanged declared coefficient
    basis. Their binary64 snapshots must agree exactly: identical parsed
    fields, local elapsed values and deterministic term order require no
    numerical tolerance. Missing coefficient identities remain missing;
    no packed or normalised field is fabricated. No uncertainty is
    propagated from error columns and no file is modified.

    Examples
    --------
    >>> from pathlib import Path
    >>> from tempfile import TemporaryDirectory
    >>> from pygeoid.io._record_index import _record_index
    >>> from pygeoid.io._temporal_output import _encode_temporal_gfc
    >>> header = dict(modelname="Synthetic", product_type="gravity_field",
    ...     earth_gravity_constant="4", radius="2", max_degree="0",
    ...     errors="no", format="icgem2.0")
    >>> rows = ["gfct 0 0 2 0 20240101.0000 20240201.0000".split()]
    >>> limits = dict(source_limit=1000, content_limit=1000, line_limit=100,
    ...               index_limit=1000)
    >>> with TemporaryDirectory() as folder:
    ...     left, right = Path(folder) / "a", Path(folder) / "b"
    ...     with left.open("wb") as f:
    ...         _encode_temporal_gfc(header, rows, f)
    ...     with right.open("wb") as f:
    ...         _encode_temporal_gfc(header, rows, f)
    ...     with (_record_index(left, **limits) as a,
    ...           _record_index(right, **limits) as b):
    ...         report = _temporal_roundtrip(a, b, epochs=[datetime(2024, 1, 1)],
    ...             convention="gregorian-julian-year", endpoint="half-open")
    >>> report.snapshots[0].exported[0].value
    (2.0, 0.0)
    """
    if endpoint != "half-open" or convention != "gregorian-julian-year":
        raise ValueError("Require explicit supported endpoint and year conventions")
    if not isinstance(original, _RecordIndex) or not isinstance(exported, _RecordIndex):
        raise TypeError("Expected verified record indices")
    epochs = tuple(epochs)
    if not epochs:
        raise ValueError("Expected explicit epoch probes")
    for epoch in epochs:
        _civil_elapsed(epoch, epoch, convention=convention)
    header, static, temporal, _ = _temporal_source(original)
    other_header, other_static, other_temporal, opaque = _temporal_source(exported)
    if header != other_header:
        raise ValueError("Temporal header or error layout changed")
    if header.get(b"format") != "icgem2.0" or not temporal:
        raise ValueError("Require explicit version-two changing validity")
    if opaque:
        raise ValueError("Unexpected opaque canonical output records")
    # Source inspection needs only the layout fields. Require a complete
    # gravity-field header for the output, even when both inputs agree.
    if any(key.decode("latin-1") not in _KEYS for key in other_header):
        raise ValueError("Unexpected exported temporal header field")
    prefix = b"".join(exported.line(i).raw for i in range(len(other_header) + 1))
    _header(_lines(BytesIO(prefix)), unnormalised=header.get(b"norm") == "unnormalized")
    errors = header[b"errors"]
    width = 5 + 2 * len(_ERRORS[errors])
    _check_records(static, temporal, other_static, other_temporal, width)
    checked = []
    for epoch in epochs:
        before = _snapshot(static, temporal, epoch, convention=convention)
        after = _snapshot(other_static, other_temporal, epoch, convention=convention)
        if before != after:
            raise ValueError(f"Temporal coefficient snapshot changed at {epoch!s}")
        checked.append(_EpochComparison(epoch, before, after))
    return _Roundtrip(
        _identity(original),
        _identity(exported),
        tuple(sorted(static)),
        tuple(sorted(temporal)),
        errors,
        convention,
        endpoint,
        tuple(checked),
    )
