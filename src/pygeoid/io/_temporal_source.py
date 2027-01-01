"""Inspect indexed static and temporal version-one or version-two records."""

from ._icgem import _ERRORS, _RECORDS, _integer, _number
from ._record_index import _section_records
from ._segment_index import _segment_index
from ._temporal_tokens import _group_temporal, _temporal_tokens


def _temporal_source(index):
    """Return raw static entries, grouped terms and opaque records.

    For explicit version two, each coefficient maps to ordered half-open
    windows and their terms. The version-one output layout is unchanged.
    """
    degree = None
    version = None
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
            version = header.get(b"format", "icgem1.0")
            if (
                version not in ("icgem1.0", "icgem2.0")
                or header.get(b"product_type", "gravity_field") != "gravity_field"
                or header.get(b"errors") not in _ERRORS
                or b"max_degree" not in header
            ):
                raise ValueError("Incomplete or incompatible temporal layout")
            degree = _integer(header[b"max_degree"])
        elif kind == "record":
            if key == b"gfc":
                width = 5 + 2 * len(_ERRORS[header[b"errors"]])
                if len(raw) < width:
                    raise ValueError("Incomplete static term")
                n, m = map(_integer, raw[1:3])
                if (n, m) in static or m > n or n > degree:
                    raise ValueError("Invalid static term")
                v = tuple(map(_number, raw[3:width]))
                if (m == 0 and v[1] != 0) or any(x < 0 for x in v[2:]):
                    raise ValueError("Invalid static value")
                static[n, m] = (ordinal, raw, v)
            elif version == "icgem2.0":
                temporal.append((ordinal, raw))
            else:
                temporal.append(
                    _temporal_tokens(
                        raw,
                        errors=header[b"errors"],
                        max_degree=degree,
                        location=ordinal,
                    )
                )
        elif (
            version == "icgem2.0" and key and key.decode("latin-1").lower() in _RECORDS
        ):
            raise ValueError("Repeated declaration or invalid coefficient keyword")
        else:
            opaque.append((ordinal, record))
    if degree is None:
        raise ValueError("Missing end_of_head")
    if version == "icgem2.0":
        if not temporal and static:
            return header, static, {}, tuple(opaque)
        grouped = _segment_index(temporal, errors=header[b"errors"], max_degree=degree)
        if set(static) & grouped.keys():
            raise ValueError("Conflicting static coefficient")
        for windows in grouped.values():
            for _, terms in windows:
                for term in terms.values():
                    term["record"] = index.line(term["location"])
    else:
        grouped = _group_temporal(temporal, static=static)
    return header, static, grouped, tuple(opaque)
