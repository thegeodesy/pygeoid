"""Pinned resolution of declared monthly coefficient solutions."""

from collections.abc import Mapping
from datetime import datetime

from ._monthly_coverage import _month_index, _monthly_coverage, _MonthlyRecord


def _monthly_selection(records, *, centre, release, first, last, pins):
    """Return (month, selected record or None) pairs; pins map months to editions."""
    if not isinstance(pins, Mapping):
        raise ValueError("Expected monthly edition pins")
    for month, edition in pins.items():
        _month_index(month)
        if not isinstance(edition, str) or not edition.strip():
            raise ValueError("Invalid edition pin")
    rows = tuple(records)
    for r in rows:
        if not isinstance(r, _MonthlyRecord):
            raise TypeError("Expected monthly records")
        if r.centre != centre or r.release != release:
            continue
        ts = (r.start, r.end, r.epoch)
        if any(
            not isinstance(t, datetime) or t.tzinfo is not None or t.fold for t in ts
        ):
            raise ValueError("Expected unambiguous civil datetime scale")
        if (
            not r.start <= r.epoch < r.end
            or any(
                not isinstance(name, str) or not name.strip()
                for name in (r.edition, r.filename)
            )
            or not isinstance(r.sha256, str)
            or len(r.sha256) != 64
            or any(x not in "0123456789abcdef" for x in r.sha256)
        ):
            raise ValueError("Invalid epoch or pinned source identity")
    groups = _monthly_coverage(
        rows, centre=centre, release=release, first=first, last=last
    )
    unused = set(pins)
    result = []
    for group in groups:
        records = set(group.records)
        editions = {}
        for row in records:
            if row.edition in editions and editions[row.edition] != row:
                raise ValueError("Conflicting monthly edition metadata or hashes")
            editions[row.edition] = row
        if group.month in pins:
            unused.remove(group.month)
            if pins[group.month] not in editions:
                raise ValueError("Stale monthly edition pin")
            selected = editions[pins[group.month]]
        elif group.competing or group.duplicates:
            raise ValueError("Explicit pin required for duplicate monthly solution")
        else:
            selected = next(iter(records), None)
        result.append((group.month, selected))
    if unused:
        raise ValueError("Pin outside monthly coverage")
    return tuple(result)
