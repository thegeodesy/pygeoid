"""Explicit indexed unnormalised static rows and original source identity."""

from ._icgem import _RECORDS, _header
from ._record_index import _section_records
from ._unnormalised_rows import _unnormalised_rows


def _unnormalised_source(index, *, csphase):
    """Decode a complete static triangle retaining indexed lexemes by ordinal."""
    if type(csphase) is not bool:
        raise ValueError("Explicit phase required")

    def lines():
        for ordinal in range(len(index)):
            text = index.line(ordinal).raw.decode("latin-1")
            parts = text.split()
            if parts:
                yield ordinal + 1, parts, text

    header = _header(lines(), unnormalised=True)
    records = []
    data = False
    for ordinal, kind, key, rec in _section_records(index):
        if kind == "end":
            data = True
        elif kind == "record":
            if key != b"gfc":
                raise ValueError("Require a static field")
            raw = tuple(x[0].decode("latin-1") for x in rec.tokens())
            records.append((ordinal, raw))
        elif data and key and key.decode("latin-1").lower() in _RECORDS:
            raise ValueError("Repeated declaration in coefficient data")
    coefficients, errors = _unnormalised_rows(
        (r for _, r in records),
        degree=header["max_degree"],
        errors=header["errors"],
        csphase=csphase,
    )
    return (
        coefficients,
        errors,
        tuple(records),
        (index.source_digest, index.content_digest, index.member),
        csphase,
    )
