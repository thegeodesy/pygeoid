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
