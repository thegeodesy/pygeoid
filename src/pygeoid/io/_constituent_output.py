"""Canonical constituent and Love number text with exact meaningful lexemes."""

from numbers import Integral

from ._amplitude_phase import _amplitude_phase
from ._constituent_pairs import _constituent_pairs
from ._icgem import _integer, _number
from ._tide_fields import _tide_fields


def _constituent_output(tokens, *, errors, max_degree):
    """Validate then canonicalise whitespace only, retaining decimal lexemes."""
    raw = tuple(tokens)
    if not raw or any(
        not isinstance(x, str)
        or not x.isascii()
        or not x
        or any(c.isspace() for c in x)
        for x in raw
    ):
        raise ValueError("Invalid scalar record token")
    if raw[0] == "lovnr":
        if (
            not isinstance(max_degree, Integral)
            or isinstance(max_degree, bool)
            or max_degree < 0
        ):
            raise ValueError("Invalid maximum degree")
        f = _tide_fields(raw, errors=errors)
        if _integer(f["degree"]) > max_degree:
            raise ValueError("Love degree outside band")
        _number(f["love_number"])
    else:
        width = 7 if errors == "no" else 9
        if len(raw) != width:
            raise ValueError("Unrepresentable trailing record metadata")
        validate = (
            _amplitude_phase if raw[0] in ("oap", "aap", "cap") else _constituent_pairs
        )
        validate([(0, raw)], errors=errors, max_degree=max_degree)
    return " ".join(raw) + "\n"
