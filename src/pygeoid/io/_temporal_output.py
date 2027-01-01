"""Canonical individual temporal records from retained source lexemes."""

from io import BytesIO

from ._icgem import _ERRORS, _KEYS, _header, _integer, _lines, _number
from ._segmented_tokens import _segment_groups, _segmented_tokens
from ._temporal_tokens import _group_temporal, _temporal_tokens
from ._validity_windows import _validity_windows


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


def _encode_temporal_gfc(header, records, stream):
    """Validate and write a complete supplied static/temporal ASCII stream.

    Header values and record lexemes are retained; only whitespace and
    header order are canonicalised. Record order is caller-supplied, and
    no absent coefficient or validity window is filled. No parser or
    output-path policy is introduced.
    """
    order = (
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
    if (
        "format" not in header
        or set(header) - _KEYS
        or any(
            not isinstance(v, str)
            or not v.isascii()
            or not v.isprintable()
            or not v
            or any(c.isspace() for c in v)
            for v in header.values()
        )
    ):
        raise ValueError("Expected explicit, representable temporal header")
    head = "".join(f"{k} {header[k]}\n" for k in order if k in header) + "end_of_head\n"
    parsed = _header(
        _lines(BytesIO(head.encode("ascii"))),
        unnormalised=header.get("norm") == "unnormalized",
    )
    version, errors, maximum = parsed["format"], parsed["errors"], parsed["max_degree"]
    width = 5 + 2 * len(_ERRORS[errors])
    lines = []
    static = set()
    temporal = []
    for location, record in enumerate(records):
        raw = tuple(record)
        if raw and raw[0] == "gfc":
            if len(raw) != width or any(
                not isinstance(x, str)
                or not x
                or not x.isascii()
                or not x.isprintable()
                or any(c.isspace() for c in x)
                for x in raw
            ):
                raise ValueError("Invalid static record")
            n, m = map(_integer, raw[1:3])
            values = tuple(map(_number, raw[3:]))
            if (
                (n, m) in static
                or m > n
                or n > maximum
                or (m == 0 and values[1] != 0)
                or any(v < 0 for v in values[2:])
            ):
                raise ValueError("Invalid or duplicate static coefficient")
            static.add((n, m))
            line = " ".join(raw) + "\n"
        else:
            if any(not isinstance(x, str) or not x.isprintable() for x in raw):
                raise ValueError("Invalid temporal lexeme")
            line = _temporal_output(
                raw, version=version, errors=errors, max_degree=maximum
            )
            temporal.append((location, raw))
        if len(line) > 65536:
            raise ValueError("Excessive record length")
        lines.append(line)
    if not temporal:
        raise ValueError("Expected temporal records")
    if version == "icgem1.0":
        _group_temporal(
            [
                _temporal_tokens(raw, errors=errors, max_degree=maximum, location=loc)
                for loc, raw in temporal
            ],
            static=static,
        )
    else:
        groups, bases = _segment_groups(temporal, errors=errors, max_degree=maximum)
        if any((key[0], key[1]) in static for key in groups):
            raise ValueError("Conflicting static coefficient")
        _validity_windows(bases, bases[0][1])
    stream.write((head + "".join(lines)).encode("ascii"))
