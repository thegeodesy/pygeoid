"""Inspect static support without converting coefficients to binary64."""

from array import array

from thegeodesy.numerics import harmonic_index, harmonic_size

from ._decimal_coefficients import _PATTERN
from ._icgem import _integer
from ._record_index import _section_records


def _sparse_support(index, *, degree, packed_limit):
    """Return packed first-line ordinals and explicit zero positions.

    The logical budget covers nine bytes per packed entry (first ordinal
    plus one and zero flag) and three 64-bit indices per duplicate.
    Python object overhead and per-degree summaries are additional.
    Each degree summary gives the occupied count and highest order.
    """
    if type(degree) is not int or degree < 0 or type(packed_limit) is not int:
        raise ValueError("Invalid declared degree or budget")
    size = harmonic_size(degree)
    if size * 9 > packed_limit:
        raise ValueError("Packed support budget exceeded")
    declared = None
    for ordinal, kind, key, record in _section_records(index):
        if kind == "header" and key == b"max_degree":
            if declared is not None:
                raise ValueError("Duplicate declared degree")
            fields = record.tokens()
            next(fields)
            declared = _integer(next(fields, (b"",))[0].decode("latin-1"))
        if kind == "end":
            if declared != degree:
                raise ValueError("Declared degree mismatch")
            start = ordinal + 1
            break
    else:
        raise ValueError("Missing end_of_head")

    first = array("Q", [0]) * size
    zero = bytearray(size)
    duplicates = []
    for ordinal in range(start, len(index)):
        tokens = (p[0].decode("latin-1") for p in index.line(ordinal).tokens())
        if next(tokens, "") != "gfc":
            continue
        n, m = _integer(next(tokens, "")), _integer(next(tokens, ""))
        if m > n or n > degree:
            raise ValueError("Invalid coefficient identity")
        i = harmonic_index(n, m)
        c, s = next(tokens, ""), next(tokens, "")
        if not _PATTERN.fullmatch(c) or not _PATTERN.fullmatch(s):
            raise ValueError("Invalid coefficient lexeme")
        if first[i]:
            if (len(duplicates) + 1) * 24 + size * 9 > packed_limit:
                raise ValueError("Duplicate location budget exceeded")
            duplicates.append((i, first[i] - 1, ordinal))
            continue
        first[i] = ordinal + 1
        # Zero is lexical: ignore exponent size entirely.
        zero[i] = all(
            not any(
                ch in "123456789" for ch in t.lower().replace("d", "e").split("e")[0]
            )
            for t in (c, s)
        )
    orders = []
    for n in range(degree + 1):
        start = harmonic_index(n, 0)
        row = first[start : start + n + 1]
        orders.append(
            (
                sum(bool(x) for x in row),
                max((m for m, x in enumerate(row) if x), default=None),
            )
        )
    return dict(
        declared=degree,
        actual=max((n for n, o in enumerate(orders) if o[0]), default=None),
        first=first,
        zero=zero,
        orders=tuple(orders),
        duplicates=tuple(duplicates),
    )
