"""Explicit monthly reference support and difference weights."""

from datetime import datetime

from ._monthly_mean import _monthly_mean


def _reference_period(rows, *, start, end, weighting, gap_policy):
    """Use naive civil windows with explicit gaps and no inferred coverage.

    Return monthly differences including observations outside the reference
    period. Report excluded identifiers and actual clipped windows.
    """

    def ordered(lo, hi):
        return (
            all(
                isinstance(v, datetime) and v.tzinfo is None and not v.fold
                for v in (lo, hi)
            )
            and lo < hi
        )

    if (
        not ordered(start, end)
        or weighting not in ("duration", "equal")
        or gap_policy not in ("skip", "reject")
    ):
        raise ValueError("Invalid reference period policy")
    selected = []
    excluded = []
    ids = set()
    windows = []
    for key, model, lo, hi in rows:
        if key in ids or not ordered(lo, hi):
            raise ValueError("Invalid reference window")
        ids.add(key)
        a, b = max(lo, start), min(hi, end)
        if a >= b:
            excluded.append((key, "outside reference"))
            selected.append((key, model, 0.0))
            continue
        if model is None:
            excluded.append((key, "missing"))
            if gap_policy == "reject":
                raise ValueError("Missing reference month")
            selected.append((key, None, 0.0))
            continue
        windows.append((a, b))
        selected.append(
            (key, model, (b - a).total_seconds() if weighting == "duration" else 1)
        )
    windows.sort()
    if any(a[1] > b[0] for a, b in zip(windows, windows[1:])):
        raise ValueError("Overlapping reference support")
    return (
        _monthly_mean(selected, gap_policy="skip", include_outside=True),
        tuple(excluded),
        tuple(windows),
    )
