"""Civil date lexemes for ICGEM temporal coefficients."""

import re
from datetime import date, datetime
from typing import NamedTuple


class _DateToken(NamedTuple):
    raw: str
    civil: date | datetime


def _decode_date(token):
    """Retain an exact date or minute-resolution civil datetime, without scale.

    A day-only lexeme does not establish midnight. Reject invalid tokens
    with their spelling intact, including unsupported sub-minute precision.
    """
    if not isinstance(token, str) or not re.fullmatch(
        r"[0-9]{8}(?:\.[0-9]{4})?", token
    ):
        raise ValueError(f"Invalid ICGEM date {token!r}")
    try:
        y, m, d = int(token[:4]), int(token[4:6]), int(token[6:8])
        civil = (
            date(y, m, d)
            if len(token) == 8
            else datetime(y, m, d, int(token[9:11]), int(token[11:13]))
        )
    except ValueError as exc:
        raise ValueError(f"Invalid ICGEM date {token!r}") from exc
    return _DateToken(token, civil)
