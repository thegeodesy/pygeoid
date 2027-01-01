"""Bounded exact decimal-to-binary-scaled coefficient tokens."""

import math
import re
from decimal import Decimal
from typing import NamedTuple

_PATTERN = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eEdD][+-]?[0-9]+)?")


class _ScaledCoefficient(NamedTuple):
    raw: str
    mantissa: float
    exponent: int


def _decimal_coefficient(token, *, error=False):
    """Round an exact decimal to a binary64 mantissa and separate exponent.

    Accept at most 4096 token characters and absolute decimal exponent
    100000 before rational conversion to bound integer allocation. A zero
    retains its sign and exponent zero. Nonzero mantissas are in [0.5,1)
    in absolute value; ties round to even.
    """
    if not isinstance(token, str) or len(token) > 4096 or not _PATTERN.fullmatch(token):
        raise ValueError("Invalid decimal coefficient token")
    text = token.lower().replace("d", "e")
    # Bound the literal exponent before Decimal applies context-specific
    # handling for exponents beyond its own implementation limit.
    exponent = text.partition("e")[2]
    if exponent:
        digits = exponent.lstrip("+-0") or "0"
        if len(digits) > 6 or int(digits) > 100000:
            raise ValueError("Decimal exponent exceeds budget")
    value = Decimal(text)
    if abs(value.as_tuple().exponent) > 100000 or abs(value.adjusted()) > 100000:
        raise ValueError("Decimal exponent exceeds budget")
    if error and value < 0:
        raise ValueError("Negative coefficient standard error")
    if not value:
        return _ScaledCoefficient(token, -0.0 if value.is_signed() else 0.0, 0)
    a, b = value.copy_abs().as_integer_ratio()
    e = a.bit_length() - b.bit_length()
    below = a < (b << e) if e >= 0 else (a << -e) < b
    if below:
        e -= 1
    e += 1
    numerator, denominator = (a, b << e) if e >= 0 else (a << (-e), b)
    m = numerator / denominator
    if m == 1.0:
        m, e = 0.5, e + 1
    return _ScaledCoefficient(
        token, math.copysign(m, -1 if value.is_signed() else 1), e
    )
