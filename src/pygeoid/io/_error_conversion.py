"""Loss classification for an explicitly requested ICGEM error layout."""

from collections.abc import Mapping, Set
from typing import NamedTuple

from ._decimal_coefficients import _decimal_coefficient
from ._icgem import _ERRORS, _integer
from ._record_index import _RecordIndex
from ._temporal_source import _temporal_source


class _ErrorEntry(NamedTuple):
    row: object
    family: str
    component: str
    token: str | None
    source_state: str
    target_state: str
    action: str


class _ErrorConversion(NamedTuple):
    source_layout: str
    target_layout: str
    entries: tuple[_ErrorEntry, ...]
    omitted_families: tuple[str, ...]
    unsupported_families: tuple[str, ...]

    @property
    def dropped(self):
        """Observed entries, including zero, omitted by the target layout."""
        return tuple(entry for entry in self.entries if entry.action == "drop")

    @property
    def unavailable(self):
        """Entries requested on output but unavailable from source evidence."""
        return tuple(
            entry for entry in self.entries if entry.target_state == "unavailable"
        )

    @property
    def representable(self):
        """Whether all requested sigma slots can be filled from evidence."""
        return not self.unsupported_families and not self.unavailable


def _classify_error_conversion(rows, *, source_layout, target_layout):
    """Classify sigma evidence for each requested coefficient record export.

    Parameters
    ----------
    rows : iterable of pairs
        Unique, hashable source row identities and mappings of declared
        error family to ordered C/S token pairs. Tokens are original decimal
        strings (including D exponents); None for a declared slot denotes
        unavailable evidence. A missing declared pair is likewise unavailable.
        There must be no family outside the source declaration.
    source_layout, target_layout : {'no', 'formal', 'calibrated',
                                    'calibrated_and_formal'}
        Independently declared source and requested output error layouts.

    Returns
    -------
    _ErrorConversion
        Entries in source row order, calibrated before formal and C before S.
        Source state is 'absent' (family not declared), 'unavailable'
        (declared but no evidence supplied), 'zero', or 'present' (nonzero).
        Target state is 'absent' for an omitted family, otherwise its
        original zero/present state or 'unavailable'. Actions are 'retain',
        'drop' (including observed zero), 'unavailable' (requested but not
        evidenced), or 'none'. Omitted and unsupported declared families
        remain visible even for an empty table. Representable concerns only
        requested sigma slots, not full coefficient export feasibility.

    Notes
    -----
    No missing sigma is synthesised and no family is renamed, calibrated,
    combined or propagated. Values remain in the original coefficient basis
    and units (per year for trends). Inactive zonal S slots remain separate
    evidence. The ICGEM 2023 gravity-field layouts (pp. 2–4) declare
    calibrated C/S before formal C/S when both are included. An unavailable
    slot is in-memory evidence of an incomplete declaration, not a legal
    numeric ICGEM placeholder. This operation neither writes files nor
    assumes that a coefficient missing from the supplied rows is zero.

    Examples
    --------
    >>> report = _classify_error_conversion(
    ...     [(7, {"calibrated": ("-0", "2D-4"), "formal": ("3", "4")})],
    ...     source_layout="calibrated_and_formal", target_layout="formal")
    >>> [(e.row, e.family, e.source_state) for e in report.dropped]
    [(7, 'calibrated', 'zero'), (7, 'calibrated', 'present')]
    >>> report.representable
    True
    """
    if (
        not isinstance(source_layout, str)
        or source_layout not in _ERRORS
        or not isinstance(target_layout, str)
        or target_layout not in _ERRORS
    ):
        raise ValueError("Unknown coefficient error layout")
    source, target = _ERRORS[source_layout], _ERRORS[target_layout]
    order = _ERRORS["calibrated_and_formal"]
    omitted = tuple(name for name in source if name not in target)
    unsupported = tuple(name for name in target if name not in source)
    if isinstance(rows, (str, bytes, Mapping, Set)):
        raise ValueError("Expected ordered coefficient rows")
    entries, seen = [], set()
    for row, errors in rows:
        try:
            duplicate = row in seen
            seen.add(row)
        except TypeError as exc:
            raise ValueError("Expected a hashable row identity") from exc
        if row is None or duplicate:
            raise ValueError("Missing or duplicate row identity")
        if not isinstance(errors, Mapping) or set(errors) - set(source):
            raise ValueError("Error evidence disagrees with source declaration")
        for family in order:
            pair = errors.get(family, (None, None))
            if isinstance(pair, (str, bytes, Mapping, Set)):
                raise ValueError("Expected an ordered C/S error pair")
            try:
                pair = tuple(pair)
            except TypeError as exc:
                raise ValueError("Expected an ordered C/S error pair") from exc
            if len(pair) != 2:
                raise ValueError("Expected an ordered C/S error pair")
            for component, token in zip(("C", "S"), pair, strict=True):
                if family not in source:
                    state = "absent"
                elif token is None:
                    state = "unavailable"
                else:
                    # Separate exponent prevents binary64 underflow from
                    # turning nonzero declared evidence into a false zero.
                    scaled = _decimal_coefficient(token, error=True)
                    state = "zero" if scaled.mantissa == 0 else "present"
                observed = state in ("zero", "present")
                if family in target:
                    after = state if observed else "unavailable"
                    action = "retain" if observed else "unavailable"
                else:
                    after = "absent"
                    action = "drop" if observed else "none"
                entries.append(
                    _ErrorEntry(row, family, component, token, state, after, action)
                )
    return _ErrorConversion(
        source_layout, target_layout, tuple(entries), omitted, unsupported
    )


class _IndexedErrorRow(NamedTuple):
    ordinal: int
    keyword: str
    degree: int
    order: int
    tail: tuple[str, ...]


class _IndexedErrorConversion(NamedTuple):
    source_digest: str
    content_digest: str
    member: str | None
    comparison: _ErrorConversion


def _indexed_error_conversion(index, *, target_layout):
    """Classify a verified gravity-field record index in physical row order.

    Parameters
    ----------
    index : _RecordIndex
        Open index of a static or temporal ICGEM gravity field, with the
        original source and selected member identity.
    target_layout : str
        Explicit requested output error layout.

    Returns
    -------
    _IndexedErrorConversion
        Original container/member digests and classification. Each row
        identity contains its zero-based physical ordinal, keyword,
        degree, order and exact required temporal tail (dates/period).
        Legacy 'dot' retains its original keyword. Original sigma tokens
        are preserved, including inactive order-zero sine entries.

    Notes
    -----
    Existing indexed source parsing validates record layout and grouping.
    Malformed numeric records or missing required fields are rejected,
    not repaired. Its binary64 numeric range restrictions apply. Use the
    lower-level comparison for incomplete evidence and scaled decimal
    sigmas already validated by their owning workflow. The comparison
    does not alter the index, open a destination or evaluate a field.
    """
    if not isinstance(index, _RecordIndex):
        raise TypeError("Expected a verified coefficient record index")
    header, static, temporal, _ = _temporal_source(index)
    source_layout = header[b"errors"]
    families = _ERRORS[source_layout]
    width = 5 + 2 * len(families)
    version_two = header.get(b"format") == "icgem2.0"
    records = [(ordinal, raw, 0) for ordinal, raw, _ in static.values()]
    for groups in temporal.values():
        terms = (
            (term for _, group in groups for term in group.values())
            if version_two
            else groups.values()
        )
        for term in terms:
            raw = term["raw"]
            tail = (
                2 + int(raw[0] in ("asin", "acos"))
                if version_two
                else int(raw[0] in ("gfct", "asin", "acos"))
            )
            records.append((term["location"], raw, tail))

    def evidence():
        for ordinal, raw, tail in sorted(records, key=lambda row: row[0]):
            n, m = map(_integer, raw[1:3])
            identity = _IndexedErrorRow(
                ordinal, raw[0], n, m, raw[width : width + tail]
            )
            yield (
                identity,
                {
                    family: raw[5 + 2 * i : 7 + 2 * i]
                    for i, family in enumerate(families)
                },
            )

    comparison = _classify_error_conversion(
        evidence(), source_layout=source_layout, target_layout=target_layout
    )
    return _IndexedErrorConversion(
        index.source_digest, index.content_digest, index.member, comparison
    )
