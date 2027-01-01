"""Source-indexed partitions of explicit civil validity windows."""

from typing import NamedTuple

from ._record_index import _RecordIndex
from ._temporal_source import _temporal_source
from ._validity_windows import _instant


class _SourceSpan(NamedTuple):
    """One complete original member-relative half-open byte span."""

    coefficient: tuple[int, int]
    keyword: str
    raw_period: str | None
    window: tuple[str, str] | None
    ordinal: int
    start: int
    end: int


class _TemporalSlice(NamedTuple):
    """A half-open civil interval and its active temporal source spans."""

    start: str
    end: str
    terms: tuple[_SourceSpan, ...]


class _TemporalPartition(NamedTuple):
    """Source identity, static spans and ordered half-open changing slices."""

    requested: tuple[str, str]
    endpoint: str
    source_digest: str
    content_digest: str
    member: str | None
    header: tuple[tuple[bytes, str], ...]
    static: tuple[_SourceSpan, ...]
    slices: tuple[_TemporalSlice, ...]

    def at(self, instant):
        """Return owning static and temporal spans at an explicit minute."""
        target = _instant(instant)
        for part in self.slices:
            if _instant(part.start) <= target < _instant(part.end):
                return _source_order((*self.static, *part.terms))
        raise ValueError("Instant outside the half-open request")


def _source_order(spans):
    return tuple(sorted(spans, key=lambda s: s.ordinal))


def _span(ident, keyword, period, window, ordinal, record):
    return _SourceSpan(
        ident, keyword, period, window, ordinal, record.start, record.end
    )


def _temporal_partition(index, start, end, *, endpoint):
    r"""Partition a requested interval without evaluating coefficients.

    Parameters
    ----------
    index : _RecordIndex
        Open verified member index. Reuses the existing temporal source
        reader and its overlap, keyword and matching-window validation.
    start, end : str
        Explicit minute-resolution ICGEM civil date lexemes
        (yyyymmdd.hhmm), with start strictly before end.
    endpoint : {'half-open'}
        Explicit left-inclusive, right-exclusive ownership, matching the
        existing indexed validity convention. No other policy is inferred.

    Returns
    -------
    _TemporalPartition
        Header and verified source/member identity, constant static spans
        once, and changing slices in chronological order. Each slice's
        terms remain in physical source order. Record spans are offsets
        and ordinals in the original member, not a rewritten source;
        the original term window and raw period lexeme remain attached.
        Static spans apply throughout the request. Slices cover exactly
        [start, end), and at() returns the later slice's owning records
        at a shared boundary.

    Raises
    ------
    ValueError
        For unresolved endpoint policy, invalid civil dates, missing
        requested temporal coverage, incompatible or overlapping intervals,
        unsupported legacy temporal validity, or an empty coefficient set.

    Notes
    -----
    Only explicitly present coefficient identities are partitioned.
    A completely absent coefficient is not declared zero. Date tokens
    are civil labels, not a resolved time scale or elapsed year fraction.
    Static-only sources may be version one or two; changing version-one
    records have no indexed end date and are refused. The source reader
    validates numeric record fields, but no temporal term is evaluated,
    interpolated, extrapolated or combined. Original uncertainty tokens
    remain in their member byte spans.

    Examples
    --------
    >>> from pathlib import Path
    >>> from tempfile import TemporaryDirectory
    >>> from pygeoid.io._record_index import _record_index
    >>> with TemporaryDirectory() as folder:
    ...     path = Path(folder) / "synthetic.gfc"
    ...     _ = path.write_text(
    ...         "format icgem2.0\nerrors no\nmax_degree 1\nend_of_head\n"
    ...         "gfct 1 0 1 0 20240101.0000 20240201.0000\n"
    ...         "gfct 1 0 2 0 20240201.0000 20240301.0000\n")
    ...     with _record_index(path, source_limit=1000, content_limit=1000,
    ...                        line_limit=100, index_limit=1000) as index:
    ...         part = _temporal_partition(index, "20240115.0000",
    ...                                    "20240215.0000", endpoint="half-open")
    >>> part.at("20240201.0000")[0].ordinal
    5
    """
    if endpoint != "half-open":
        raise ValueError("Require explicit half-open endpoint ownership")
    if not isinstance(index, _RecordIndex):
        raise TypeError("Expected a verified record index")
    lo, hi = _instant(start), _instant(end)
    if lo >= hi:
        raise ValueError("Request must have strictly increasing endpoints")
    header, static, temporal, _ = _temporal_source(index)
    if temporal and header.get(b"format", "icgem1.0") != "icgem2.0":
        raise ValueError("Unresolved legacy temporal validity")
    if not static and not temporal:
        raise ValueError("No explicitly present coefficients")
    constant = _source_order(
        _span(ident, "gfc", None, None, entry[0], index.line(entry[0]))
        for ident, entry in static.items()
    )
    # Clip source windows to the request without changing their raw
    # origin/end tokens. Require complete coverage per changing identity
    # before returning any output.
    cuts = {lo: start, hi: end}
    covered = {}
    for ident, windows in temporal.items():
        cursor = lo
        pieces = []
        for window, terms in windows:
            a, b = map(_instant, window)
            if b <= lo or a >= hi:
                continue
            x, y = max(a, lo), min(b, hi)
            if x != cursor:
                raise ValueError(f"Unresolved requested coverage for {ident}")
            cuts.setdefault(x, window[0])
            cuts.setdefault(y, window[1])
            spans = _source_order(
                _span(
                    ident,
                    term["raw"][0],
                    term["raw_period"],
                    window,
                    term["location"],
                    term["record"],
                )
                for term in terms.values()
            )
            pieces.append((x, y, spans))
            cursor = y
        if cursor != hi:
            raise ValueError(f"Unresolved requested coverage for {ident}")
        covered[ident] = pieces

    # A sweep through the union of change times, retaining pointers into
    # each coefficient's validated ordered windows rather than searching
    # all records repeatedly. Static records are not duplicated per slice.
    positions = dict.fromkeys(covered, 0)
    times = sorted(cuts)
    slices = []
    for a, b in zip(times, times[1:]):
        active = []
        for ident, pieces in covered.items():
            i = positions[ident]
            if pieces[i][1] == a:
                i += 1
                positions[ident] = i
            active.extend(pieces[i][2])
        slices.append(_TemporalSlice(cuts[a], cuts[b], _source_order(active)))
    return _TemporalPartition(
        (start, end),
        endpoint,
        index.source_digest,
        index.content_digest,
        index.member,
        tuple(header.items()),
        constant,
        tuple(slices),
    )
