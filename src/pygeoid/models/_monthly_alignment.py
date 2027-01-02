"""Align supplied monthly solutions without modifying their scientific content."""

from datetime import datetime
from typing import NamedTuple

from ._model import GravityModel


class _MonthlySolution(NamedTuple):
    month: tuple[int, int]
    release: str
    coverage: tuple[datetime, datetime]
    model: GravityModel


class _AlignedMonth(NamedTuple):
    month: tuple[int, int]
    release: str
    left: _MonthlySolution | None
    right: _MonthlySolution | None
    availability: str
    same_coverage: bool | None


def _month_index(month):
    if (
        not isinstance(month, tuple)
        or len(month) != 2
        or any(type(v) is not int for v in month)
        or not 1 <= month[0] <= 9999
        or not 1 <= month[1] <= 12
    ):
        raise ValueError("Expected a calendar year-month pair")
    return (month[0] - 1) * 12 + month[1] - 1


def _index_solutions(rows):
    indexed = {}
    for month, release, coverage, model in rows:
        i = _month_index(month)
        if not isinstance(release, str) or not release.strip():
            raise ValueError("Expected a declared release")
        if (
            not isinstance(coverage, tuple)
            or len(coverage) != 2
            or any(
                not isinstance(t, datetime) or t.tzinfo is not None or t.fold
                for t in coverage
            )
            or coverage[0] >= coverage[1]
        ):
            raise ValueError("Expected ordered, unambiguous civil coverage")
        if not isinstance(model, GravityModel):
            raise ValueError("Expected a supplied gravity model")
        key = i, release
        if key in indexed:
            raise ValueError("Duplicate or conflicting monthly identity")
        indexed[key] = _MonthlySolution(month, release, coverage, model)
    return indexed


def _monthly_alignment(left, right, *, release, first, last):
    """Match two supplied collections on an exact declared release and month.

    Parameters
    ----------
    left, right : iterable
        Rows (month, release, coverage, model) from each centre. Month
        is a (year, month) pair; coverage is the actual half-open interval
        of naive civil datetime endpoints on a common declared scale.
        Neither the month nor the coverage is inferred from the other.
        The model is a supplied GravityModel. Omit unavailable solutions.
    release : str
        Exact release label to select from both collections.
    first, last : tuple of int
        Inclusive calendar year-month bounds of the requested ledger.

    Returns
    -------
    tuple of _AlignedMonth
        One row per requested month in chronological order. Original models
        and windows are retained, with availability 'both', 'left-only',
        'right-only' or 'neither'. The same_coverage flag compares exact
        declared endpoints and is None where either solution is unavailable.

    Notes
    -----
    Repeated (month, release) identities within either collection are
    rejected, even outside the requested bounds. Other releases cannot
    replace missing solutions. Matching declared windows alone does not
    establish equality of the actual sampling or averaging operators.
    No catalogue access, interpolation, model conversion or scientific
    differencing is performed.

    Examples
    --------
    >>> ledger = _monthly_alignment([], [], release="R1",
    ...                             first=(2020, 12), last=(2021, 1))
    >>> [(row.month, row.availability) for row in ledger]
    [((2020, 12), 'neither'), ((2021, 1), 'neither')]
    """
    if not isinstance(release, str) or not release.strip():
        raise ValueError("Expected a declared release")
    start, stop = _month_index(first), _month_index(last)
    if start > stop:
        raise ValueError("Reversed month bounds")
    lhs, rhs = _index_solutions(left), _index_solutions(right)
    ledger = []
    for i in range(start, stop + 1):
        year, month = divmod(i, 12)
        a, b = lhs.get((i, release)), rhs.get((i, release))
        if a is not None and b is not None:
            availability = "both"
            same_coverage = a.coverage == b.coverage
        else:
            same_coverage = None
            if a is not None:
                availability = "left-only"
            elif b is not None:
                availability = "right-only"
            else:
                availability = "neither"
        ledger.append(
            _AlignedMonth(
                (year + 1, month + 1), release, a, b, availability, same_coverage
            )
        )
    return tuple(ledger)
