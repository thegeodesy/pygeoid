"""Observed subinterval support for monthly coefficient references."""

from calendar import monthrange
from datetime import datetime, timedelta
from typing import NamedTuple

from ._model import GravityModel
from ._monthly_mean import _monthly_mean


class _MonthlySupport(NamedTuple):
    key: str
    calendar_window: tuple[datetime, datetime] | None
    observed_windows: tuple[tuple[datetime, datetime], ...]
    calendar_seconds: float
    observed_seconds: float
    calendar_weight: float
    equal_weight: int


def _ordered(lo, hi):
    return (
        all(
            isinstance(t, datetime) and t.tzinfo is None and not t.fold
            for t in (lo, hi)
        )
        and lo < hi
    )


def _clip(lo, hi, start, end):
    a, b = max(lo, start), min(hi, end)
    return (a, b) if a < b else None


def _monthly_weights(rows, *, start, end):
    """Build per-solution support and raw reference weights.

    Parameters
    ----------
    rows : iterable
        (ID, model or None, month start, month end, observed intervals)
        rows. Month bounds describe a whole nominal calendar month,
        including explicit gaps (model None, empty intervals). Supply
        every observed arc as an endpoint pair within that month.
    start, end : datetime
        Requested half-open reference interval. All times are naive
        civil datetimes with days of 86400 seconds, as in the existing
        reference-period operation.

    Returns
    -------
    tuple of _MonthlySupport
        Input order, clipped nominal calendar window and observed arcs,
        nominal exposure and observed duration in seconds. The raw
        calendar weight is nominal exposure for solutions with positive
        clipped observed duration, otherwise zero. Observed seconds are
        the raw duration weight; equal weight counts each supported
        solution once regardless of its number of arcs.

    Notes
    -----
    Distinct IDs and nominal months are required. Overlapping or duplicate
    arcs are rejected before clipping, including outside the reference.
    Adjacent arcs are valid. No missing days are filled, duration inferred
    from a month label, or UTC leap-second corrections applied. Calendar
    exposure records the intended window even for a missing model.

    Examples
    --------
    >>> from thegeodesy import u
    >>> from thegeodesy.numerics import Harmonics
    >>> m = GravityModel(name="A", body="Earth", frame="F",
    ...     tide_system="zero-tide", gm=1*u.m**3/u.s**2, radius=1*u.m,
    ...     coefficients=Harmonics([1], [0]))
    >>> lo, hi = datetime(2020, 2, 1), datetime(2020, 3, 1)
    >>> support, = _monthly_weights(
    ...     [("Feb", m, lo, hi, [(lo, datetime(2020, 2, 3))])],
    ...     start=lo, end=hi)
    >>> support.calendar_seconds / 86400, support.observed_seconds / 86400
    (29.0, 2.0)
    """
    if not _ordered(start, end):
        raise ValueError("Invalid reference period")
    result = []
    ids = set()
    months = set()
    for key, model, lo, hi, intervals in rows:
        if (
            not isinstance(key, str)
            or not key.strip()
            or key in ids
            or not _ordered(lo, hi)
            or lo.day != 1
            or lo.time() != datetime.min.time()
            or hi - lo != timedelta(days=monthrange(lo.year, lo.month)[1])
            or lo in months
        ):
            raise ValueError("Invalid or repeated nominal month")
        if model is not None and not isinstance(model, GravityModel):
            raise ValueError("Expected a monthly gravity model or gap")
        ids.add(key)
        months.add(lo)
        arcs = []
        for a, b in intervals:
            if not _ordered(a, b) or not lo <= a < b <= hi:
                raise ValueError("Invalid observed interval")
            arcs.append((a, b))
        arcs.sort()
        if any(a[1] > b[0] for a, b in zip(arcs, arcs[1:])):
            raise ValueError("Overlapping observed support")
        if model is None and arcs:
            raise ValueError("Missing solution cannot have observed support")
        calendar = _clip(lo, hi, start, end)
        observed = tuple(
            clipped for a, b in arcs if (clipped := _clip(a, b, start, end)) is not None
        )
        exposure = (calendar[1] - calendar[0]).total_seconds() if calendar else 0.0
        duration = sum((b - a for a, b in observed), timedelta()).total_seconds()
        result.append(
            _MonthlySupport(
                key,
                calendar,
                observed,
                exposure,
                duration,
                exposure if duration else 0.0,
                int(duration > 0),
            )
        )
    return tuple(result)


def _observation_reference(rows, *, start, end, weighting, gap_policy):
    """Apply monthly reference and anomaly operations to observed support.

    Rows and times follow _monthly_weights. Weighting is 'duration',
    'calendar' or 'equal'. Gap policy 'reject' refuses nominally selected
    months without observed support; 'skip' retains them at zero weight.
    Unobserved days between valid arcs are excluded from duration weights
    in either policy. Outside solutions retain zero-weight anomalies
    following the existing reference-period convention. Return the
    existing monthly mean result and the ordered support records.
    """
    fields = {
        "duration": "observed_seconds",
        "calendar": "calendar_weight",
        "equal": "equal_weight",
    }
    if weighting not in fields or gap_policy not in ("skip", "reject"):
        raise ValueError("Invalid reference period policy")
    rows = tuple(rows)
    support = _monthly_weights(rows, start=start, end=end)
    if gap_policy == "reject" and any(
        row.calendar_seconds and not row.observed_seconds for row in support
    ):
        raise ValueError("Missing reference support")
    selected = (
        (key, model, getattr(row, fields[weighting]))
        for (key, model, *_), row in zip(rows, support, strict=True)
    )
    return _monthly_mean(selected, gap_policy="skip", include_outside=True), support
