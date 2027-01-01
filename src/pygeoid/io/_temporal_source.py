"""Inspect indexed static and temporal version-one records."""

from ._icgem import _ERRORS, _integer, _number
from ._record_index import _section_records
from ._temporal_tokens import _group_temporal, _temporal_tokens


def _temporal_source(index):
    """Return raw static entries, grouped terms and opaque records."""
    degree = None
    header = {}
    static = {}
    temporal = []
    opaque = []
    for ordinal, kind, key, record in _section_records(index):
        raw = tuple(x[0].decode("latin-1") for x in record.tokens())
        if kind == "reset":
            header.clear()
        elif kind == "header":
            if key in header or len(raw) < 2:
                raise ValueError("Duplicate or incomplete declaration")
            header[key] = raw[1]
        elif kind == "end":
            if (
                header.get(b"format", "icgem1.0") != "icgem1.0"
                or header.get(b"product_type", "gravity_field") != "gravity_field"
                or header.get(b"errors") not in _ERRORS
                or b"max_degree" not in header
            ):
                raise ValueError("Incomplete or incompatible version-one layout")
            degree = _integer(header[b"max_degree"])
        elif kind == "record":
            if key == b"gfc":
                n, m = map(_integer, raw[1:3])
                width = 5 + 2 * len(_ERRORS[header[b"errors"]])
                if (n, m) in static or m > n or n > degree or len(raw) < width:
                    raise ValueError("Invalid static term")
                v = tuple(map(_number, raw[3:width]))
                if (m == 0 and v[1] != 0) or any(x < 0 for x in v[2:]):
                    raise ValueError("Invalid static value")
                static[n, m] = (ordinal, raw, v)
            else:
                temporal.append(
                    _temporal_tokens(
                        raw,
                        errors=header[b"errors"],
                        max_degree=degree,
                        location=ordinal,
                    )
                )
        else:
            opaque.append((ordinal, record))
    if degree is None:
        raise ValueError("Missing end_of_head")
    return header, static, _group_temporal(temporal, static=static), tuple(opaque)
