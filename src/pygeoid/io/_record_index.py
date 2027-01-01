"""Bounded random inspection of coefficient bytes, without decoding."""

from array import array
from contextlib import contextmanager
from typing import NamedTuple

from ._coefficient_offsets import _line_offsets, _token_spans
from ._coefficient_stream import _coefficient_stream


class _Record(NamedTuple):
    raw: bytes
    start: int
    end: int

    def tokens(self):
        """Iterate original lexemes and member-relative spans."""
        return _token_spans(self.raw, self.start)


class _RecordIndex:
    def __init__(self, stream, offsets, source, content, member):
        self._stream = stream
        self._offsets = offsets
        self.source_digest = source
        self.content_digest = content
        self.member = member

    def __len__(self):
        if self._stream.closed:
            raise ValueError("Record index is closed")
        return len(self._offsets) - 1

    def line(self, ordinal):
        """Read a zero-based physical line, including its original ending."""
        if type(ordinal) is not int or not 0 <= ordinal < len(self):
            raise IndexError("Invalid line ordinal")
        lo, hi = self._offsets[ordinal : ordinal + 2]
        self._stream.seek(lo)
        raw = self._stream.read(hi - lo)
        if len(raw) != hi - lo:
            raise ValueError("Invalid snapshot offset")
        return _Record(raw, lo, hi)


@contextmanager
def _record_index(
    path, *, member=None, source_limit, content_limit, line_limit, index_limit
):
    """Index physical lines in one verified snapshot.

    index_limit bounds the logical packed offset bytes (8 bytes per endpoint
    on conventional platforms); array allocator overhead is additional.
    """
    offsets = array("Q", [0])
    if type(index_limit) is not int or index_limit < offsets.itemsize:
        raise ValueError("Invalid index byte budget")
    with _coefficient_stream(
        path, member=member, source_limit=source_limit, content_limit=content_limit
    ) as (stream, source, content, selected):
        for _, lo, hi in _line_offsets(stream, line_limit=line_limit):
            if lo != offsets[-1] or hi <= lo or hi >= 2 ** (8 * offsets.itemsize):
                raise ValueError("Invalid record offsets")
            if (len(offsets) + 1) * offsets.itemsize > index_limit:
                raise ValueError("Record index budget exceeded")
            offsets.append(hi)
        yield _RecordIndex(stream, offsets, source, content, selected)


def _section_records(index, *, section=None, keyword=None):
    """Iterate ordinal, section, keyword and original record lazily.

    The final begin_of_head resets effective header declarations.
    Unknown lines retain their section and exact tokens.
    """
    from ._icgem import _KEYS, _TIME

    header_keys = _KEYS | {"water_density", "gravity_constant"}
    record_keys = _TIME | {"gfc", "lovnr", "ocs", "acs", "ccs", "oap", "aap", "cap"}
    start = None
    end = len(index)
    for ordinal in range(end):
        tok = next(index.line(ordinal).tokens(), None)
        if tok and tok[0] == b"begin_of_head":
            start = ordinal
        elif tok and tok[0] == b"end_of_head":
            end = ordinal
            break
    for ordinal in range(len(index)):
        rec = index.line(ordinal)
        tok = next(rec.tokens(), None)
        key = None if tok is None else tok[0]
        if ordinal <= end and key == b"begin_of_head":
            kind = "reset"
        elif ordinal == end:
            kind = "end"
        elif start is not None and ordinal < start:
            kind = "preamble"
        elif ordinal < end:
            kind = (
                "header"
                if key and key.decode("latin-1") in header_keys
                else "uninterpreted"
            )
        else:
            kind = (
                "record"
                if key and key.decode("latin-1") in record_keys
                else "uninterpreted"
            )
        if (section is None or kind == section) and (keyword is None or key == keyword):
            yield ordinal, kind, key, rec


class _TokenEdit(NamedTuple):
    ordinal: int
    start: int
    end: int
    original: bytes
    replacement: bytes


class _EditPlan(NamedTuple):
    source_digest: str
    content_digest: str
    member: str | None
    edits: tuple[_TokenEdit, ...]


def _plan_token_replacements(index, edits, *, source_digest, content_digest, member):
    """Validate replacements of whole contiguous tokens in one snapshot.

    Coordinates are original member-relative, half-open byte offsets and
    the original bytes must match. Separators between tokens are immutable.
    A plan does not modify the index, original path or archive.
    """
    if not isinstance(index, _RecordIndex):
        raise TypeError("Expected source-backed record index")
    len(index)
    if (source_digest, content_digest, member) != (
        index.source_digest,
        index.content_digest,
        index.member,
    ):
        raise ValueError("Stale source or member identity")
    checked = []
    for edit in edits:
        if not isinstance(edit, _TokenEdit):
            raise TypeError("Expected token edit")
        if (
            any(type(x) is not int for x in (edit.ordinal, edit.start, edit.end))
            or not isinstance(edit.original, bytes)
            or not isinstance(edit.replacement, bytes)
            or not edit.original
            or not edit.replacement
            or b"\r" in edit.replacement
            or b"\n" in edit.replacement
            or not 0 <= edit.ordinal < len(index)
        ):
            raise ValueError("Invalid token edit")
        rec = index.line(edit.ordinal)
        start, end = edit.start, edit.end
        if (
            not rec.start <= start < end <= rec.end
            or rec.raw[start - rec.start : end - rec.start] != edit.original
        ):
            raise ValueError("Stale record span")
        tokens = [(lo, hi) for _, lo, hi in rec.tokens() if start <= lo and hi <= end]
        if not tokens or tokens[0][0] != start or tokens[-1][1] != end:
            raise ValueError("Expected complete token boundaries")
        new = [(lo, hi) for _, lo, hi in _token_spans(edit.replacement, 0)]
        if not new or new[0][0] != 0 or new[-1][1] != len(edit.replacement):
            raise ValueError("Expected replacement tokens")
        old_gaps = tuple(
            rec.raw[a[1] - rec.start : b[0] - rec.start]
            for a, b in zip(tokens, tokens[1:])
        )
        new_gaps = tuple(edit.replacement[a[1] : b[0]] for a, b in zip(new, new[1:]))
        if old_gaps != new_gaps:
            raise ValueError("Replacement changes within-line whitespace")
        checked.append(edit)
    checked.sort(key=lambda edit: edit.start)
    if any(a.end > b.start for a, b in zip(checked, checked[1:])):
        raise ValueError("Overlapping token edits")
    return _EditPlan(source_digest, content_digest, member, tuple(checked))


def _edited_records(index, plan):
    """Yield edited member records, validating the plan before any output."""
    if not isinstance(plan, _EditPlan):
        raise TypeError("Expected edit plan")
    plan = _plan_token_replacements(
        index,
        plan.edits,
        source_digest=plan.source_digest,
        content_digest=plan.content_digest,
        member=plan.member,
    )
    edits = iter(plan.edits)
    edit = next(edits, None)
    for ordinal in range(len(index)):
        rec = index.line(ordinal)
        if edit is None or edit.ordinal != ordinal:
            yield rec.raw
            continue
        pieces = []
        start = rec.start
        while edit is not None and edit.ordinal == ordinal:
            pieces.extend(
                (rec.raw[start - rec.start : edit.start - rec.start], edit.replacement)
            )
            start = edit.end
            edit = next(edits, None)
        pieces.append(rec.raw[start - rec.start :])
        yield b"".join(pieces)
