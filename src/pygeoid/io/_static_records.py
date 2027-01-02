"""Canonical static GFC records with explicit source declarations."""

from collections.abc import Mapping, Set
from io import BytesIO
from tempfile import SpooledTemporaryFile

import numpy as np
from thegeodesy.numerics import harmonic_index, harmonic_size

from ._coefficient_presence import _validate_presence
from ._coefficient_stream import _CONTENT_LIMIT
from ._decimal_coefficients import _decimal_coefficient
from ._icgem import _ERRORS, _KEYS, _header, _integer, _lines, _number

_ORDER = (
    "modelname",
    "product_type",
    "earth_gravity_constant",
    "radius",
    "max_degree",
    "errors",
    "norm",
    "tide_system",
    "format",
)


def _token(value):
    return (
        isinstance(value, str)
        and value.isascii()
        and value.isprintable()
        and bool(value)
        and not any(c.isspace() for c in value)
    )


def _static_record(tokens, *, degree, errors, unnormalised):
    """Validate one complete record; do not convert its declared basis."""
    if isinstance(tokens, (str, bytes, Mapping, Set)):
        raise ValueError("Expected ordered static record tokens")
    raw = tuple(tokens)
    if (
        len(raw) != 5 + 2 * len(_ERRORS[errors])
        or raw[0] != "gfc"
        or not all(map(_token, raw))
    ):
        raise ValueError("Invalid static record or field count")
    n, m = map(_integer, raw[1:3])
    if m > n or n > degree:
        raise ValueError("Invalid degree or order")
    if unnormalised:
        values = [
            _decimal_coefficient(v, error=i >= 2).mantissa
            for i, v in enumerate(raw[3:])
        ]
    else:
        values = [_number(v) for v in raw[3:]]
    if (m == 0 and values[1] != 0) or any(v < 0 for v in values[2:]):
        raise ValueError("Invalid coefficient or standard error")
    # Positive standard errors in inactive order-zero sine slots remain
    # explicitly present in the source record, unlike decoded Harmonics.
    line = (" ".join(("gfc", str(n), str(m), *raw[3:])) + "\n").encode("ascii")
    if len(line) > 65536:
        raise ValueError("Excessive static record length")
    return harmonic_index(n, m), line


def _encode_static_records(header, records, stream, *, zero_degrees=()):
    """Write a strict canonical static record table to a binary stream.

    Header mapping values and record values are explicit ASCII lexemes.
    Keep the decimal spelling (including signed zero and D exponents),
    declared normalisation, optional header defaults and all error slots.
    Reorder header keys and records by degree/order, without interpreting
    source comments or extensions. Extra fields are refused, not discarded.
    Only explicitly absent whole positive degrees are permitted. The
    caller retains that omission declaration separately, as ICGEM has no
    header keyword for it. No omitted coefficient is replaced by zero.

    Validate the full table before writing. A bounded spool avoids holding
    all coefficient lexemes in memory. This is record encoding, not
    coefficient-basis conversion or source-byte replay.
    """
    if (
        not isinstance(header, Mapping)
        or set(header) - _KEYS
        or any(not _token(v) for v in header.values())
    ):
        raise ValueError("Invalid or unrepresentable static header")
    head = (
        "".join(f"{k} {header[k]}\n" for k in _ORDER if k in header) + "end_of_head\n"
    ).encode("ascii")
    if any(len(line) > 65536 for line in head.splitlines(keepends=True)):
        raise ValueError("Excessive static header length")
    unnormalised = header.get("norm") == "unnormalized"
    parsed = _header(_lines(BytesIO(head)), unnormalised=unnormalised)
    degree, errors = parsed["max_degree"], parsed["errors"]
    offsets = np.full(harmonic_size(degree), -1, dtype=np.int64)
    sizes = np.zeros(len(offsets), dtype=np.int32)
    with SpooledTemporaryFile(max_size=8 << 20, mode="w+b") as spool:
        for row in records:
            i, line = _static_record(
                row, degree=degree, errors=errors, unnormalised=unnormalised
            )
            if offsets[i] != -1:
                raise ValueError("Duplicate static coefficient")
            start = spool.tell()
            if start + len(line) + len(head) > _CONTENT_LIMIT:
                raise ValueError("Static output size budget exceeded")
            offsets[i] = start
            sizes[i] = len(line)
            spool.write(line)
        _validate_presence(offsets >= 0, degree, zero_degrees=zero_degrees)
        stream.write(head)
        for i in np.flatnonzero(offsets >= 0):
            spool.seek(int(offsets[i]))
            stream.write(spool.read(int(sizes[i])))
