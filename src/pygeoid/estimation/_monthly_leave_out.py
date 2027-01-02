"""Leave-one-active-month sensitivity of an observed monthly reference."""

from math import fsum
from typing import NamedTuple

from thegeodesy.numerics import Harmonics

from pygeoid.models._monthly_mean import _monthly_mean
from pygeoid.models._monthly_weights import _observation_reference


class _OmittedMonth(NamedTuple):
    month: str
    fixed_weights: tuple[float, ...]
    retained_weight: float
    observed_seconds: float
    coverage_fraction: float
    reference: tuple
    change: Harmonics


class _MonthlyLeaveOut(NamedTuple):
    interval: tuple
    weighting: str
    support: tuple
    observed_seconds: float
    coverage_fraction: float
    baseline: tuple
    omissions: tuple[_OmittedMonth, ...]


def _monthly_leave_out(rows, *, start, end, weighting, gap_policy):
    """Recalculate an observed monthly reference omitting each active month.

    Parameters
    ----------
    rows : iterable
        Existing observation-reference rows (ID, aligned gravity model or
        None, nominal month start, nominal month end, observed intervals).
        Original input order is retained.
    start, end : datetime
        Fixed, requested half-open reference interval, using naive civil
        days of 86400 seconds.
    weighting : {'duration', 'calendar', 'equal'}
        Existing observation-reference raw weighting policy.
    gap_policy : {'skip', 'reject'}
        Existing gap policy, applied to the original observations before
        intentionally excluding each active month.

    Returns
    -------
    _MonthlyLeaveOut
        Original interval, observed support, baseline reference and
        ordered omissions. Observed seconds and coverage fraction refer
        to retained observed exposure over the unchanged requested
        interval. Each omission contains the baseline-normalised weight
        vector with the omitted weight set to zero, its retained sum,
        the recomputed monthly-mean result with re-normalised weights,
        and the signed coefficient change (omitted reference minus
        baseline). Both weight vectors follow the baseline live IDs,
        including zero-weight outside solutions. Permanent gaps remain
        absent. The fixed weight vector is not an estimate of a mean
        over unobserved days.

    Notes
    -----
    The original clipped observing arcs and nominal calendar support
    remain unchanged in the returned support. Intentional omission
    excludes that month from reference contribution, but retains its
    observed model for anomalies. No missing observation is zero-filled
    or replacement month brought into the interval. Coefficients and
    changes are dimensionless in the unchanged expansion basis; no
    covariance is inferred. At least two active months are required.

    Examples
    --------
    >>> from datetime import datetime
    >>> from thegeodesy import u
    >>> from pygeoid.models import GravityModel
    >>> def model(x):
    ...     return GravityModel(name="M", body="Earth", frame="F",
    ...         tide_system="zero-tide", gm=4*u.m**3/u.s**2, radius=2*u.m,
    ...         coefficients=Harmonics([x], [0]))
    >>> jan = datetime(2024, 1, 1)
    >>> feb = datetime(2024, 2, 1)
    >>> mar = datetime(2024, 3, 1)
    >>> result = _monthly_leave_out(
    ...     [("Jan", model(1), jan, feb, [(jan, feb)]),
    ...      ("Feb", model(3), feb, mar, [(feb, mar)])],
    ...     start=jan, end=mar, weighting="equal", gap_policy="reject")
    >>> [float(row.change.cosine[0]) for row in result.omissions]
    [1.0, -1.0]
    """
    rows = tuple(rows)
    baseline, support = _observation_reference(
        rows, start=start, end=end, weighting=weighting, gap_policy=gap_policy
    )
    ids, weights = baseline[:2]
    active = tuple(key for key, weight in zip(ids, weights, strict=True) if weight > 0)
    if len(active) < 2:
        raise ValueError("Leave-one-out reference requires at least two active months")
    fields = {
        "duration": "observed_seconds",
        "calendar": "calendar_weight",
        "equal": "equal_weight",
    }
    raw_weights = {r.key: getattr(r, fields[weighting]) for r in support}
    exposure = {r.key: r.observed_seconds for r in support}
    total_seconds = (end - start).total_seconds()
    observed = fsum(exposure[key] for key in active)
    omissions = []
    for omitted in active:
        reference = _monthly_mean(
            (
                (key, model, 0 if key == omitted else raw_weights[key])
                for key, model, *_ in rows
            ),
            gap_policy="skip",
            include_outside=True,
        )
        fixed = tuple(
            0.0 if key == omitted else float(weight)
            for key, weight in zip(ids, weights, strict=True)
        )
        duration = fsum(exposure[key] for key in active if key != omitted)
        # With original normalised weight w, old reference =
        # w*x + (1-w)*new reference. The recomputed anomaly x-new
        # retains the existing centred summation's small differences.
        anomaly = dict(reference[3])[omitted].coefficients
        weight = weights[ids.index(omitted)]
        change = Harmonics(-weight * anomaly.cosine, -weight * anomaly.sine)
        omissions.append(
            _OmittedMonth(
                omitted,
                fixed,
                fsum(fixed),
                duration,
                duration / total_seconds,
                reference,
                change,
            )
        )
    return _MonthlyLeaveOut(
        (start, end),
        weighting,
        support,
        observed,
        observed / total_seconds,
        baseline,
        tuple(omissions),
    )
