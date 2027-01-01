"""Ordered half-open civil validity windows for explicit version-two base terms."""

from datetime import datetime
from numbers import Integral

from ._icgem_dates import _decode_date


def _instant(token):
    t = _decode_date(token).civil
    if not isinstance(t, datetime):
        raise ValueError("ICGEM 2.0 requires explicit HHMM")
    return t


def _validity_windows(records, instant):
    """Return mapping of coefficient IDs to ordered intervals and selected row.

    Records are ((degree, order), start lexeme, end lexeme); missing coverage
    returns None for that identity. No time scale or interpolation inferred.
    """
    target = _instant(instant)
    groups = {}
    for ident, start, end in records:
        if (
            not isinstance(ident, tuple)
            or len(ident) != 2
            or any(not isinstance(i, Integral) or isinstance(i, bool) for i in ident)
            or not 0 <= ident[1] <= ident[0]
        ):
            raise ValueError("Expected a valid degree and order")
        lo, hi = _instant(start), _instant(end)
        if lo >= hi:
            raise ValueError("Empty or reversed validity window")
        groups.setdefault(ident, []).append((lo, hi, start, end))
    out = {}
    for key, rows in groups.items():
        rows.sort()
        if any(a[1] > b[0] for a, b in zip(rows, rows[1:])):
            raise ValueError("Overlapping or duplicate validity windows")
        selected = next(((a, b) for lo, hi, a, b in rows if lo <= target < hi), None)
        out[key] = (tuple((a, b) for _, _, a, b in rows), selected)
    return out
