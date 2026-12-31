"""Offline grouping of declared monthly solutions, without selection."""

from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True, slots=True)
class _MonthlyRecord:
    centre: str
    release: str
    month: tuple[int, int]
    edition: str
    start: datetime
    end: datetime
    epoch: datetime
    filename: str
    sha256: str


@dataclass(frozen=True, slots=True)
class _MonthlyCoverage:
    month: tuple[int, int]
    records: tuple[_MonthlyRecord, ...]
    duplicates: bool
    competing: bool


def _month_index(month):
    y, m = month
    if (
        type(y) is not int
        or type(m) is not int
        or not 1 <= y <= 9999
        or not 1 <= m <= 12
    ):
        raise ValueError("Invalid year-month")
    return (y - 1) * 12 + m - 1


def _monthly_coverage(records, *, centre, release, first, last):
    """Group immutable source records by their declared month, inclusive.

    Duplicates remain present; competing distinct declarations are not
    resolved. Coverage windows and epochs are never inferred from months.
    """
    if any(not isinstance(x, str) or not x.strip() for x in (centre, release)):
        raise ValueError("Expected an explicit centre and release")
    start, stop = _month_index(first), _month_index(last)
    if start > stop:
        raise ValueError("Reversed month bounds")
    groups = {}
    for row in records:
        if row.centre != centre or row.release != release:
            continue
        i = _month_index(row.month)
        if not row.start < row.end:
            raise ValueError("Invalid record coverage window")
        if start <= i <= stop:
            groups.setdefault(i, []).append(row)
    result = []
    for i in range(start, stop + 1):
        y, m = divmod(i, 12)
        rows = tuple(
            sorted(
                groups.get(i, ()),
                key=lambda r: (
                    r.edition,
                    r.start.isoformat(),
                    r.end.isoformat(),
                    r.epoch.isoformat(),
                    r.filename,
                    r.sha256,
                ),
            )
        )
        unique = set(rows)
        result.append(
            _MonthlyCoverage(
                (y + 1, m + 1), rows, len(rows) > len(unique), len(unique) > 1
            )
        )
    return tuple(result)
