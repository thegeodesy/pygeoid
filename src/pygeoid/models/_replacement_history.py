"""Private audit of explicitly supplied monthly coefficient substitutions."""

from dataclasses import dataclass

from ._low_degree import _valid_month
from ._model import ModelSource, _label


def _ordinal(month):
    if not _valid_month(month):
        raise ValueError("Invalid calendar month")
    return 12 * month[0] + month[1]


def _term(key):
    if (
        not isinstance(key, tuple)
        or len(key) != 3
        or key[0] not in ("C", "S")
        or type(key[1]) is not int
        or type(key[2]) is not int
        or not 0 <= key[2] <= key[1]
        or (key[0] == "S" and key[2] == 0)
    ):
        raise ValueError("Invalid real coefficient selector")


@dataclass(frozen=True, slots=True)
class _ReplacementRecord:
    """Declare a replacement already performed on pinned source records.

    Parameters
    ----------
    identity : str
        Unique operation label.
    original, correction : ModelSource
        Full source identities, including member and decoding notes.
    first, last : tuple of int
        Inclusive first and last calendar months.
    terms : tuple
        Ordered unique real coefficient selectors (C or S, degree, order).
    supersedes : str or None
        Explicit predecessor label for a second replacement of exactly
        its same monthly range and term set. Otherwise overlaps are refused.

    Notes
    -----
    Records document caller-supplied evidence, not an inferred conversion.
    No source observations, new coefficients, uncertainty, normalisation or
    time-scale changes are created by this audit.
    """

    identity: str
    original: ModelSource
    correction: ModelSource
    first: tuple[int, int]
    last: tuple[int, int]
    terms: tuple
    supersedes: str | None = None

    def __post_init__(self):
        _label(self.identity)
        if self.supersedes is not None:
            _label(self.supersedes)
        if not isinstance(self.original, ModelSource) or not isinstance(
            self.correction, ModelSource
        ):
            raise TypeError("Require full pinned source identities")
        if _ordinal(self.first) > _ordinal(self.last):
            raise ValueError("Reversed replacement range")
        if not isinstance(self.terms, tuple) or not self.terms:
            raise ValueError("Require explicit coefficient selectors")
        for key in self.terms:
            _term(key)
        if len(set(self.terms)) != len(self.terms):
            raise ValueError("Repeated coefficient selector")

    @classmethod
    def from_c20(cls, identity, original, result, *, month, release, correction):
        """Verify the actual C20 selection marker and exact source note chain.

        This adapter checks the existing C20 substitution provenance, not
        the value or uncertainty of its replacement.
        """
        _ordinal(month)
        _label(release)
        if any(not isinstance(x, ModelSource) for x in (original, result, correction)):
            raise TypeError("Require pinned source declarations")
        label = f"{correction.file} SHA256 {correction.sha256}"
        if correction.member is not None:
            label += f" member {correction.member!r}"
        marker = f"C20 substitution {month[0]:04d}-{month[1]:02d} {release}: {label}"
        notes = (
            *original.notes,
            marker,
            *(f"C20 source note {s}" for s in correction.notes),
        )
        if (result.file, result.sha256, result.member, result.notes) != (
            original.file,
            original.sha256,
            original.member,
            notes,
        ):
            raise ValueError(
                "C20 substitution provenance does not match declared sources"
            )
        return cls(identity, original, correction, month, month, (("C", 2, 0),))


@dataclass(frozen=True, slots=True)
class _ReplacementHistory:
    """Validate ordered records against the original monthly pin inventory.

    Parameters
    ----------
    pins : tuple
        Unique (calendar month, ModelSource) records for observed months.
    records : tuple of _ReplacementRecord
        Ordered supplied substitution provenance, kept without rewriting.

    Notes
    -----
    A gap cannot support a replacement. Overlapping time and term selections
    require one named predecessor with the same scope. Sequential corrections
    must explicitly supersede the active preceding record; partial overlaps
    are not silently split. No coefficient or uncertainty data are modified.

    Examples
    --------
    >>> a, b = ModelSource("a", "a"*64), ModelSource("b", "b"*64)
    >>> m = (2024, 1)
    >>> row = _ReplacementRecord("r", a, b, m, m, (("C",2,0),))
    >>> _ReplacementHistory(((m,a),), (row,)).for_month(m)[("C",2,0)] == b
    True
    """

    pins: tuple
    records: tuple[_ReplacementRecord, ...]

    def __post_init__(self):
        if not isinstance(self.pins, tuple) or not isinstance(self.records, tuple):
            raise TypeError("Require immutable ordered pins and records")
        pins = {}
        for month, pin in self.pins:
            k = _ordinal(month)
            if k in pins or not isinstance(pin, ModelSource):
                raise ValueError("Invalid or repeated original month pin")
            pins[k] = pin
        active = {}
        seen = set()
        for row in self.records:
            if not isinstance(row, _ReplacementRecord) or row.identity in seen:
                raise ValueError("Invalid or repeated replacement identity")
            seen.add(row.identity)
            lo, hi = _ordinal(row.first), _ordinal(row.last)
            covered = [pin for key, pin in pins.items() if lo <= key <= hi]
            if len(covered) != hi - lo + 1 or any(p != row.original for p in covered):
                raise ValueError("Original pin or calendar support does not match")
            overlap = [
                old
                for old in active.values()
                if old.first <= row.last
                and old.last >= row.first
                and set(old.terms) & set(row.terms)
            ]
            if overlap or row.supersedes is not None:
                if (
                    len(overlap) != 1
                    or row.supersedes != overlap[0].identity
                    or row.first != overlap[0].first
                    or row.last != overlap[0].last
                    or set(row.terms) != set(overlap[0].terms)
                ):
                    raise ValueError("Undeclared or partially overlapping replacement")
                del active[row.supersedes]
            active[row.identity] = row

    def for_month(self, month):
        """Return final correction pins by selector for an observed month."""
        _ordinal(month)
        if month not in dict(self.pins):
            raise ValueError("Month is not observed")
        return {
            term: row.correction
            for row in self.records
            if row.first <= month <= row.last
            for term in row.terms
        }
