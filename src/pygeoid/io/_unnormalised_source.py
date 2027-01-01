"""Explicit indexed unnormalised static rows and original source identity."""

from sys import getsizeof

from thegeodesy.numerics import harmonic_size

from ._icgem import _ERRORS, _RECORDS, _header
from ._record_index import _section_records
from ._unnormalised_rows import _unnormalised_rows

# Bound retained Python lexemes separately from packed conversion arrays.
# Include container overhead and space for the final tuple of records.
_RECORD_LIMIT = 128 * 1024**2
_PACKED_LIMIT = 256 * 1024**2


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
    count = harmonic_size(header["max_degree"])
    width = 2 * (1 + len(_ERRORS[header["errors"]]))
    # Allow for mantissas, exponents, converted arrays and working copies.
    if count * (32 * width + 1) > _PACKED_LIMIT:
        raise ValueError("Unnormalised packed conversion budget exceeded")
    records = []
    retained = 0
    data = False
    for ordinal, kind, key, rec in _section_records(index):
        if kind == "end":
            data = True
        elif kind == "record":
            if key != b"gfc":
                raise ValueError("Require a static field")
            if len(records) >= count:
                raise ValueError("Excess records in complete coefficient triangle")
            raw = tuple(x[0].decode("latin-1") for x in rec.tokens())
            entry = (ordinal, raw)
            retained += (
                getsizeof(entry)
                + getsizeof(ordinal)
                + getsizeof(raw)
                + sum(map(getsizeof, raw))
                + 32
            )
            if retained > _RECORD_LIMIT:
                raise ValueError("Unnormalised retained record budget exceeded")
            records.append(entry)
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
