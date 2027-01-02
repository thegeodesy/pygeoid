"""Explicitly dated monthly gravity solutions, independent of catalogue IO."""

from collections.abc import Mapping, Set
from dataclasses import dataclass
from typing import NamedTuple

from thegeodesy.referencing import Epoch

from ._low_degree import _valid_month
from ._model import GravityModel, _label
from ._monthly_stack import _monthly_stack


class _MonthlySolution(NamedTuple):
    month: tuple[int, int]
    coverage: tuple[Epoch, Epoch] | None
    effective_epoch: Epoch | None
    model: GravityModel | None


def _month_index(month):
    if not _valid_month(month):
        raise ValueError("Expected an explicit year-month pair")
    return (month[0] - 1) * 12 + month[1] - 1


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class MonthlyGravitySeries:
    """Retain monthly solutions and their separately declared observing epochs.

    Parameters
    ----------
    centre, release : str
        Exact processing centre and release for the supplied models.
    first, last : tuple of int
        Inclusive nominal (year, month) bounds. Missing months within
        the bounds are represented explicitly, not assigned a field.
    min_degree, max_degree : int
        Inclusive band selected from every supplied model.
    complete : bool
        Explicitly require complete coefficient support.
    months : iterable
        Rows (month, coverage, effective_epoch, model), where coverage is
        a pair of scalar Epoch endpoints. The effective epoch of a
        supplied GravityModel must lie within its actual half-open
        coverage, which need not match the nominal calendar month.
        A gap has no model or effective epoch; it may retain intended
        coverage. All declared epochs use the same scale and leap-second
        table. Rows may be supplied in any order, without duplicate months.

    Attributes
    ----------
    months : tuple
        Ordered immutable rows including gaps. Each live model retains
        its original source, physical constants and selected uncertainty
        channels. Coefficients are dimensionless, GM is in m³/s² and
        expansion radius is in metres.

    Notes
    -----
    A monthly solution is supplied as such by the caller. Neither its
    observing epoch nor its coefficients are inferred from an interval
    expansion or a midpoint. No interpolation, averaging, merging or
    time-scale conversion is performed. Release labels are caller
    declarations; this class does not consult an acquisition catalogue.

    Examples
    --------
    >>> from pygeoid.models import MonthlyGravitySeries
    >>> series = MonthlyGravitySeries.from_models(
    ...     [], centre="C", release="R", first=(2024, 12), last=(2025, 1),
    ...     min_degree=0, max_degree=0, complete=True)
    >>> series.missing_months
    ((2024, 12), (2025, 1))
    >>> series.at_month((2025, 1)).model is None
    True
    """

    centre: str
    release: str
    first: tuple[int, int]
    last: tuple[int, int]
    min_degree: int
    max_degree: int
    complete: bool
    months: tuple[_MonthlySolution, ...]

    def __post_init__(self):
        _label(self.centre)
        _label(self.release)
        start, stop = _month_index(self.first), _month_index(self.last)
        if start > stop:
            raise ValueError("Reversed month bounds")
        if isinstance(self.months, (Mapping, Set, str, bytes)):
            raise ValueError("Expected explicit monthly rows")
        by_index = {}
        scale = None

        def epoch(value):
            nonlocal scale
            if not isinstance(value, Epoch) or value.shape != ():
                raise ValueError("Expected scalar declared epoch")
            identity = value.scale, value.leap_seconds_sha256
            if scale is None:
                scale = identity
            elif identity != scale:
                raise ValueError("Incompatible epoch scales or leap-second tables")
            return value

        for month, coverage, effective, model in self.months:
            index = _month_index(month)
            if index in by_index or not start <= index <= stop:
                raise ValueError("Repeated or out-of-range month")
            if coverage is not None:
                if not isinstance(coverage, (tuple, list)) or len(coverage) != 2:
                    raise ValueError("Expected coverage endpoint pair")
                lo, hi = map(epoch, coverage)
                if not lo < hi or int((hi - lo).nanoseconds) <= 0:
                    raise ValueError("Expected positive coverage duration")
                coverage = lo, hi
            if model is None:
                if effective is not None:
                    raise ValueError("Gap cannot have an effective epoch")
            elif coverage is None or not coverage[0] <= epoch(effective) < coverage[1]:
                raise ValueError("Effective epoch outside actual coverage")
            by_index[index] = _MonthlySolution(month, coverage, effective, model)

        rows = []
        for index in range(start, stop + 1):
            year, month = divmod(index, 12)
            rows.append(
                by_index.get(
                    index, _MonthlySolution((year + 1, month + 1), None, None, None)
                )
            )
        selected = _monthly_stack(
            ((f"{r.month[0]:04d}-{r.month[1]:02d}", r.model) for r in rows),
            min_degree=self.min_degree,
            max_degree=self.max_degree,
            complete=self.complete,
        )
        object.__setattr__(
            self,
            "months",
            tuple(
                row._replace(model=model)
                for row, (_, model) in zip(rows, selected, strict=True)
            ),
        )

    @classmethod
    def from_models(
        cls, rows, *, centre, release, first, last, min_degree, max_degree, complete
    ):
        """Construct a series from supplied models and actual coverage rows.

        Parameters are as for MonthlyGravitySeries. No catalogue selection
        or coefficient evaluation occurs.
        """
        return cls(
            centre=centre,
            release=release,
            first=first,
            last=last,
            min_degree=min_degree,
            max_degree=max_degree,
            complete=complete,
            months=rows,
        )

    @property
    def missing_months(self):
        """Return the ordered labels of months without a supplied solution."""
        return tuple(row.month for row in self.months if row.model is None)

    def at_month(self, month):
        """Return the exact monthly row, or raise KeyError outside coverage.

        An in-range gap has model and effective_epoch None. No nearby
        month or instantaneous snapshot is substituted.
        """
        index = _month_index(month) - _month_index(self.first)
        if not 0 <= index < len(self.months):
            raise KeyError(month)
        return self.months[index]
