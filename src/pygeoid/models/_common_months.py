"""Calendar alignment of two independently supplied monthly series."""

from typing import NamedTuple

from ._monthly_series import MonthlyGravitySeries, _month_index, _MonthlySolution


class _CommonMonth(NamedTuple):
    month: tuple[int, int]
    left: _MonthlySolution | None
    right: _MonthlySolution | None
    left_state: str
    right_state: str

    @property
    def paired(self):
        """Whether both solutions are present, unmasked and time-compatible."""
        return self.left_state == self.right_state == "available"


class _CommonMonths(NamedTuple):
    left: MonthlyGravitySeries
    right: MonthlyGravitySeries
    policy: str
    rows: tuple[_CommonMonth, ...]


def _masked_labels(series, labels):
    masked = set()
    for month in labels:
        _month_index(month)
        try:
            row = series.at_month(month)
        except KeyError as exc:
            raise ValueError("Masked month outside declared calendar") from exc
        if month in masked or row.model is None:
            raise ValueError("Masked month must identify a unique supplied solution")
        masked.add(month)
    return masked


def _state(row, masked):
    if row is None:
        return "outside"
    if row.model is None:
        return "missing"
    return "masked" if row.month in masked else "available"


def _common_months(left, right, *, policy, left_masked=(), right_masked=()):
    """Align explicitly dated monthly series on nominal calendar labels.

    Parameters
    ----------
    left, right : MonthlyGravitySeries
        Independently declared centres, releases and observing epochs.
    policy : {'union', 'intersection'}
        Select the union or intersection of declared calendar labels,
        including in-range gaps. A gap between two disjoint calendars
        is not manufactured by union.
    left_masked, right_masked : iterable of tuple of int, optional
        Explicit excluded (year, month) labels of supplied solutions.
        Omitting these declarations does not exclude any live solution.
        A masked model remains present; a gap cannot be masked.

    Returns
    -------
    _CommonMonths
        Original series and chronological rows containing the original
        monthly records and per-side states: 'available', 'masked',
        'missing' (declared gap), or 'outside' (no declared calendar
        label). Paired rows require equal actual sampling endpoints
        and effective epochs, including scale and leap-second table.

    Raises
    ------
    ValueError
        Invalid policy, masked label, or incompatible sampling
        declaration for a pair of available solutions.

    Notes
    -----
    No date inference, temporal interpolation, coefficient comparison,
    physical reference conversion or uncertainty combination is performed.
    Exact sampling metadata is necessary but not sufficient to establish
    the equality of the original averaging operators. Unpaired rows
    retain their actual observing windows, whether or not these coincide.

    Examples
    --------
    >>> opts = dict(centre="C", release="R", min_degree=0,
    ...             max_degree=0, complete=True)
    >>> a = MonthlyGravitySeries.from_models(
    ...     [], first=(2024, 12), last=(2025, 1), **opts)
    >>> b = MonthlyGravitySeries.from_models(
    ...     [], first=(2025, 1), last=(2025, 2), **opts)
    >>> result = _common_months(a, b, policy="union")
    >>> for r in result.rows:
    ...     print(r.month, r.left_state, r.right_state)
    (2024, 12) missing outside
    (2025, 1) missing missing
    (2025, 2) outside missing
    """
    if not isinstance(left, MonthlyGravitySeries) or not isinstance(
        right, MonthlyGravitySeries
    ):
        raise TypeError("Expected monthly gravity series")
    if policy not in ("union", "intersection"):
        raise ValueError("Expected union or intersection policy")
    masks = (_masked_labels(left, left_masked), _masked_labels(right, right_masked))
    a, b = ({row.month: row for row in series.months} for series in (left, right))
    labels = a.keys() | b.keys() if policy == "union" else a.keys() & b.keys()
    rows = []
    for month in sorted(labels):
        lhs, rhs = a.get(month), b.get(month)
        row = _CommonMonth(
            month, lhs, rhs, _state(lhs, masks[0]), _state(rhs, masks[1])
        )
        if row.paired:
            for x, y in zip(
                (*lhs.coverage, lhs.effective_epoch),
                (*rhs.coverage, rhs.effective_epoch),
                strict=True,
            ):
                if (x.scale, x.leap_seconds_sha256) != (
                    y.scale,
                    y.leap_seconds_sha256,
                ) or x != y:
                    raise ValueError(
                        f"Incompatible sampling window or epoch at {month}"
                    )
        rows.append(row)
    return _CommonMonths(left, right, policy, tuple(rows))
