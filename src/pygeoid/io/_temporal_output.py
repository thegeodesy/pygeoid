"""Canonical individual temporal records from retained source lexemes."""

from ._icgem import _ERRORS
from ._segmented_tokens import _segmented_tokens
from ._temporal_tokens import _temporal_tokens


def _temporal_output(tokens, *, version, errors, max_degree):
    """Validate exact field count and preserve significant values and dates."""
    raw = tuple(tokens)
    if (
        not raw
        or errors not in _ERRORS
        or any(
            not isinstance(x, str)
            or not x
            or not x.isascii()
            or any(c.isspace() for c in x)
            for x in raw
        )
    ):
        raise ValueError("Invalid temporal tokens")
    kind = raw[0]
    width = 5 + 2 * len(_ERRORS[errors])
    if version == "icgem1.0":
        if len(raw) != width + (kind in ("gfct", "asin", "acos")):
            raise ValueError("Unexpected scalar field count")
        _temporal_tokens(raw, errors=errors, max_degree=max_degree, location=0)
    elif version == "icgem2.0":
        if kind not in ("gfct", "trnd", "asin", "acos") or len(raw) != width + 2 + (
            kind in ("asin", "acos")
        ):
            raise ValueError("Unexpected interval field count")
        # A synthetic zero base validates a single contribution, without
        # asserting that its base occurs in an actual input stream.
        base = ("gfct", *raw[1:3], *(["0"] * (width - 3)), *raw[width : width + 2])
        records = [(0, raw)] if kind == "gfct" else [(0, base), (1, raw)]
        _segmented_tokens(
            records, errors=errors, max_degree=max_degree, instant=raw[width]
        )
    else:
        raise ValueError("Unsupported temporal version")
    return " ".join(raw) + "\n"
