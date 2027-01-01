"""Inspect a bounded selected ocean tide record index."""

from ._constituent_pairs import _constituent_pairs
from ._tide_header import _tide_header


def _tide_records(index, *, convert=False):
    """Return interpreted header, CS pairs and untouched unknown/AP records."""
    if convert:
        raise NotImplementedError("Tide records support inspection only")
    declarations = []
    love = []
    love_records = []
    pairs = []
    unknown = []
    allowed = {
        "product_type",
        "modelname",
        "earth_gravity_constant",
        "radius",
        "max_degree",
        "errors",
        "norm",
        "water_density",
    }
    data = False
    for ordinal in range(len(index)):
        rec = index.line(ordinal)
        raw = tuple(x[0].decode("latin-1") for x in rec.tokens())
        key = raw[0] if raw else ""
        if not data:
            if key == "begin_of_head":
                declarations.clear()
            elif key == "end_of_head":
                data = True
            elif key in allowed:
                declarations.append(raw)
            else:
                unknown.append((ordinal, rec))
        elif key == "lovnr":
            love.append(raw)
            love_records.append((ordinal, raw))
        elif key in ("ocs", "acs", "ccs"):
            pairs.append((ordinal, raw))
        else:
            unknown.append((ordinal, rec))
    if not data:
        raise ValueError("Missing end_of_head")
    h = _tide_header(declarations, love)
    h["love_records"] = tuple(love_records)
    return (
        h,
        _constituent_pairs(pairs, errors=h["errors"], max_degree=h["degree"]),
        tuple(unknown),
    )
