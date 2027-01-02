"""Subtract an independently supplied static reference from monthly fields."""

from typing import NamedTuple

from thegeodesy.referencing import Epoch

from ._degree_filter import _filtered_difference
from ._model import GravityModel
from ._monthly_residuals import _MonthlyPair
from ._monthly_series import MonthlyGravitySeries


class _ExternalMonthlyRow(NamedTuple):
    month: tuple[int, int]
    coverage: tuple[Epoch, Epoch] | None
    effective_epoch: Epoch | None
    monthly_solution: GravityModel | None
    comparison: _MonthlyPair | None


class _ExternalMonthlyReference(NamedTuple):
    series: MonthlyGravitySeries
    reference: GravityModel
    selected_reference: GravityModel
    rows: tuple[_ExternalMonthlyRow, ...]


def _external_monthly_reference(series, reference, *, reference_complete):
    """Subtract one supplied static reference on a declared monthly band.

    Parameters
    ----------
    series : MonthlyGravitySeries
        Validated ordered solution and gap records, with actual coverage
        windows, effective epochs and an explicit complete degree band.
    reference : GravityModel
        Caller-supplied static baseline with known matching body, frame,
        permanent tide system, GM and expansion radius. The reference must
        cover the complete series band; a broader band can be selected
        using the series' existing degree declaration.
    reference_complete : bool
        Must be True to assert complete supplied reference support.
        Models with declared omitted coefficient support are rejected.

    Returns
    -------
    _ExternalMonthlyReference
        Original monthly series and reference, selected reference on the
        declared common band, and one ordered row per month. Each live
        row retains its monthly model, selected reference and
        monthly-minus-reference residual. A gap retains its original
        coverage evidence but has no comparison or residual.

    Notes
    -----
    Both operands must already use the same physical expansion reference:
    no radius or GM rescaling, tide conversion, band padding or frame
    transformation. The existing paired difference helper is used with
    no filters. C/S residuals are dimensionless coefficients in that
    common fully normalised, phase-free basis. Original source identities
    and distinct marginal uncertainty channels remain on each operand;
    no covariance or residual errors are inferred. The derived residual
    has no single original source identity. Effective epochs, time
    scales, observing coverage and release/centre labels are retained
    exactly as supplied by the monthly series. No averaging, interpolation,
    temporal extrapolation or gap filling: all comparisons use the same
    supplied static reference, never a sample mean.

    Examples
    --------
    >>> from dataclasses import replace
    >>> from thegeodesy import u
    >>> from thegeodesy.numerics import Harmonics
    >>> reference = GravityModel(
    ...     name="reference", body="Earth", frame="F", tide_system="zero-tide",
    ...     gm=4*u.m**3/u.s**2, radius=2*u.m,
    ...     coefficients=Harmonics([2], [0]))
    >>> monthly = replace(reference, name="month", coefficients=Harmonics([5],[0]))
    >>> lo, hi = Epoch(2451545, scale="tt"), Epoch(2451547, scale="tt")
    >>> series = MonthlyGravitySeries.from_models(
    ...     [((2024, 1), (lo, hi), lo, monthly)], centre="C", release="R",
    ...     first=(2024, 1), last=(2024, 2),
    ...     min_degree=0, max_degree=0, complete=True)
    >>> result = _external_monthly_reference(series, reference,
    ...     reference_complete=True)
    >>> result.rows[0].comparison.residual.coefficients.cosine.tolist()
    [3.0]
    >>> result.rows[1].comparison is None
    True
    """
    if not isinstance(series, MonthlyGravitySeries) or not isinstance(
        reference, GravityModel
    ):
        raise TypeError("Expected a monthly gravity series and supplied static model")
    if series.complete is not True or reference_complete is not True:
        raise ValueError("Explicit complete monthly and reference support required")
    if (
        reference.frame is None
        or reference.tide_system is None
        or (
            reference.source
            and any("omitted" in note.lower() for note in reference.source.notes)
        )
    ):
        raise ValueError("Unknown reference convention or omitted support")

    # Validate/select the independent reference even for an all-gap series.
    # The series has already selected each monthly solution to this band.
    if (reference.first_degree, reference.degree) == (
        series.min_degree,
        series.max_degree,
    ):
        selected = reference
    else:
        selected = reference.select(
            min_degree=series.min_degree, max_degree=series.max_degree
        )
    rows = []
    for month in series.months:
        solution = month.model
        comparison = None
        if solution is not None:
            # The paired helper requires exactly aligned operands, including
            # known tide/frame, identical physical constants and band. An
            # empty filter sequence is the direct coefficient difference.
            residual, _ = _filtered_difference(
                solution,
                selected,
                filters=(),
                mode="residual",
                paired_modes={},
                complete=(True, True),
            )
            comparison = _MonthlyPair(solution, selected, residual)
        rows.append(
            _ExternalMonthlyRow(
                month.month,
                month.coverage,
                month.effective_epoch,
                solution,
                comparison,
            )
        )
    return _ExternalMonthlyReference(series, reference, selected, tuple(rows))
