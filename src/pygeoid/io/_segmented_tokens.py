"""Version-two pre-tokenised interval records and selection."""

from numbers import Integral

from ._icgem import _ERRORS, _integer, _number
from ._validity_windows import _instant, _validity_windows


def _segmented_tokens(records, *, errors, max_degree, instant):
    """Select half-open base windows and their exact matching terms."""
    groups, bases = _segment_groups(records, errors=errors, max_degree=max_degree)
    windows = _validity_windows(bases, instant)
    return {
        key: None if selected is None else groups[(*key, *selected)]
        for key, (_, selected) in windows.items()
    }


def _segment_groups(records, *, errors, max_degree):
    """Parse each interval once for either single-epoch or full indexing."""
    if (
        not isinstance(max_degree, Integral)
        or isinstance(max_degree, bool)
        or max_degree < 0
    ):
        raise ValueError("Invalid maximum degree")
    if errors not in _ERRORS:
        raise ValueError("Invalid errors declaration")
    width = 5 + 2 * len(_ERRORS[errors])
    groups = {}
    bases = []
    for location, tokens in records:
        raw = tuple(tokens)
        if not raw:
            raise ValueError(f"{location}: Empty interval record")
        kind = raw[0]
        if kind not in ("gfct", "trnd", "asin", "acos"):
            raise ValueError("Unsupported version-two term")
        periodic = kind in ("asin", "acos")
        if len(raw) < width + 2 + periodic:
            raise ValueError("Missing interval fields")
        n, m = map(_integer, raw[1:3])
        if m > n or n > max_degree:
            raise ValueError("Invalid coefficient identity")
        v = tuple(map(_number, raw[3:width]))
        if (m == 0 and v[1] != 0) or any(x < 0 for x in v[2:]):
            raise ValueError("Invalid coefficient or error")
        lo, hi = raw[width : width + 2]
        if _instant(lo) >= _instant(hi):
            raise ValueError("Invalid interval")
        period = _number(raw[width + 2]) if periodic else None
        if period is not None and period <= 0:
            raise ValueError("Invalid period")
        key = (n, m, lo, hi)
        f = groups.setdefault(key, {})
        if (kind, period) in f:
            raise ValueError("Duplicate temporal term")
        f[kind, period] = dict(raw=raw, location=location, values=v, period=period)
        if kind == "gfct":
            bases.append(((n, m), lo, hi))
    if any(("gfct", None) not in g for g in groups.values()):
        raise ValueError("Orphan contribution")
    return groups, bases
