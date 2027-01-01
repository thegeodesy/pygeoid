"""Read one pre-tokenised ICGEM 1.0 temporal record."""

from numbers import Integral

from ._icgem import _ERRORS, _integer, _number
from ._icgem_dates import _decode_date


def _temporal_tokens(tokens, *, errors, max_degree, location):
    """Return raw lexemes, location and interpreted term fields, without grouping."""
    raw = tuple(tokens)
    if (
        not isinstance(max_degree, Integral)
        or isinstance(max_degree, bool)
        or max_degree < 0
        or not raw
        or raw[0] not in ("gfct", "trnd", "dot", "asin", "acos")
        or errors not in _ERRORS
    ):
        raise ValueError(f"{location}: Invalid temporal declaration or keyword")
    kind = raw[0]
    names = _ERRORS[errors]
    extra = int(kind in ("gfct", "asin", "acos"))
    width = 5 + 2 * len(names)
    # ICGEM 2023, p. 2 permits comments after the required parameters.
    if len(raw) < width + extra:
        raise ValueError(f"{location}: Incomplete temporal field count")
    try:
        n, m = map(_integer, raw[1:3])
        if m > n or n > max_degree:
            raise ValueError("Invalid degree/order")
        c, s = map(_number, raw[3:5])
        if m == 0 and s != 0:
            raise ValueError("Inactive sine must vanish")
        sigmas = {
            name: tuple(map(_number, raw[5 + 2 * i : 7 + 2 * i]))
            for i, name in enumerate(names)
        }
        if any(x < 0 for pair in sigmas.values() for x in pair):
            raise ValueError("Negative sigma")
        date = None
        period = None
        if kind == "gfct":
            date = _decode_date(raw[width])
            if len(date.raw) != 8:
                raise ValueError("ICGEM 1.0 date must omit time")
        elif kind in ("asin", "acos"):
            period = _number(raw[width])
            if period <= 0:
                raise ValueError("Expected positive period")
    except ValueError as exc:
        raise ValueError(f"{location}: {exc}") from exc
    return dict(
        raw=raw,
        location=location,
        kind=kind,
        degree=n,
        order=m,
        C=c,
        S=s,
        errors=sigmas,
        date=date,
        period=period,
    )


def _group_temporal(terms, *, static=()):
    """Group decoded version-one terms by coefficient, kind and period."""
    groups = {}
    static = set(static)
    for term in terms:
        key = term["degree"], term["order"]
        if key in static:
            raise ValueError("Conflicting static coefficient")
        kind = term["kind"]
        identity = ("trnd" if kind == "dot" else kind, term["period"])
        group = groups.setdefault(key, {})
        if identity in group:
            raise ValueError("Duplicate temporal term")
        if kind in ("asin", "acos") and not term["period"] > 0:
            raise ValueError("Nonpositive period")
        group[identity] = term
    for group in groups.values():
        if ("gfct", None) not in group:
            raise ValueError("Missing temporal base")
        if any(t["kind"] == "dot" for t in group.values()) and any(
            t["kind"] in ("asin", "acos") for t in group.values()
        ):
            raise ValueError("Legacy dot and periodic terms conflict")
    return groups
