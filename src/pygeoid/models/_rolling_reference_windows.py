"""Calendar-labelled rolling reference support without coefficient fitting."""

from typing import NamedTuple

from ._monthly_series import MonthlyGravitySeries, _month_index, _MonthlySolution


class _RollingReferenceWindow(NamedTuple):
    label: tuple[int, int]
    first: tuple[int, int]
    last: tuple[int, int]
    months: tuple[tuple[int, int], ...]
    support: tuple[_MonthlySolution, ...]
    missing: tuple[tuple[int, int], ...]
    outside: tuple[tuple[int, int], ...]

    @property
    def complete(self):
        """Whether every nominal month has an observed solution."""
        return not self.missing and not self.outside


def _month(index):
    year, month = divmod(index, 12)
    return year + 1, month + 1


def _rolling_reference_windows(series, *, first, last, width, alignment, incomplete):
    """Enumerate calendar windows anchored to explicitly labelled months.

    Parameters
    ----------
    series : MonthlyGravitySeries
        Existing monthly support, including explicit gaps and actual
        window and epoch declarations.
    first, last : tuple of int
        Inclusive first/last anchor labels within the series.
    width : int
        Positive count of consecutive nominal calendar months per window.
    alignment : {'leading', 'trailing', 'centred-left', 'centred-right'}
        The anchor is respectively the first, last, earlier middle or
        later middle nominal month. The two centred choices coincide for
        odd widths and explicitly differ for even widths.
    incomplete : {'retain', 'skip', 'reject'}
        Keep incomplete windows with their explicit reasons, omit them,
        or refuse the requested set if any window is incomplete. An
        in-range missing solution and an outside-series month are distinct.

    Returns
    -------
    tuple of _RollingReferenceWindow
        Each anchor, inclusive requested calendar bounds and ordered
        month labels; original in-series rows, missing labels and outside
        labels remain separate. No model coefficients are evaluated.

    Notes
    -----
    Width counts calendar labels, not days, observed durations or number
    of available models. Missing months never shorten the requested
    window or shift later anchors. Actual coverage and effective epochs
    are not inferred from nominal labels or clipped. Completeness means
    availability of monthly models, not continuous daily exposure.
    Gregorian month labels before year 1 or after year 9999 are refused.
    This operation does not fit, average, interpolate or weight values.

    Examples
    --------
    >>> series = MonthlyGravitySeries.from_models(
    ...     [], centre="C", release="R", first=(2024, 12), last=(2025, 2),
    ...     min_degree=0, max_degree=0, complete=True)
    >>> row, = _rolling_reference_windows(series, first=(2025, 1),
    ...     last=(2025, 1), width=2, alignment="centred-right",
    ...     incomplete="retain")
    >>> row.months, row.complete
    (((2024, 12), (2025, 1)), False)
    """
    if not isinstance(series, MonthlyGravitySeries):
        raise TypeError("Expected MonthlyGravitySeries support")
    start, stop = _month_index(first), _month_index(last)
    left, right = _month_index(series.first), _month_index(series.last)
    if not left <= start <= stop <= right:
        raise ValueError("Anchor range outside monthly series")
    if type(width) is not int or not 1 <= width <= 9999 * 12:
        raise ValueError("Expected positive calendar month width")
    offsets = {
        "leading": 0,
        "trailing": width - 1,
        "centred-left": (width - 1) // 2,
        "centred-right": width // 2,
    }
    if alignment not in offsets or incomplete not in ("retain", "skip", "reject"):
        raise ValueError("Expected explicit alignment and incomplete-window policy")
    offset = offsets[alignment]
    if start - offset < 0 or stop - offset + width > 9999 * 12:
        raise ValueError("Reference window outside representable calendar")
    windows = []
    missing_indices = {_month_index(month) for month in series.missing_months}
    for anchor in range(start, stop + 1):
        lo, hi = anchor - offset, anchor - offset + width - 1
        inside_lo, inside_hi = max(lo, left), min(hi, right)
        missing = tuple(
            _month(i) for i in range(inside_lo, inside_hi + 1) if i in missing_indices
        )
        outside = tuple(
            _month(i) for i in (*range(lo, inside_lo), *range(inside_hi + 1, hi + 1))
        )
        if missing or outside:
            if incomplete == "reject":
                raise ValueError(f"Incomplete reference window at {_month(anchor)}")
            if incomplete == "skip":
                continue
        windows.append(
            _RollingReferenceWindow(
                _month(anchor),
                _month(lo),
                _month(hi),
                tuple(_month(i) for i in range(lo, hi + 1)),
                series.months[inside_lo - left : inside_hi - left + 1],
                missing,
                outside,
            )
        )
    return tuple(windows)
