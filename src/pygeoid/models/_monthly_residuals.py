"""Compare dated monthly solutions with distinct temporal references."""

from dataclasses import replace
from typing import NamedTuple

import numpy as np
from thegeodesy.geometry import Ellipsoid
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch

from ._model import GravityModel, _range
from ._model_pair import _ComparisonSpecification, _specified_pair


class _MonthlyPair(NamedTuple):
    monthly: GravityModel
    reference: GravityModel
    residual: GravityModel


class _MonthlyResidual(NamedTuple):
    label: str
    coverage: tuple[Epoch, Epoch] | None
    effective_epoch: Epoch | None
    monthly_solution: GravityModel | None
    mean_coverage: tuple[Epoch, Epoch] | None
    interval_mean: GravityModel | None
    midpoint_epoch: Epoch | None
    midpoint_snapshot: GravityModel | None
    specification: _ComparisonSpecification
    mean_comparison: _MonthlyPair | None
    midpoint_comparison: _MonthlyPair | None


def _by_label(rows):
    by_label = {}
    for label, *values in rows:
        if not isinstance(label, str) or not label.strip() or label in by_label:
            raise ValueError("Invalid or repeated month label")
        by_label[label] = tuple(values)
    return by_label


def _monthly_residuals(
    monthly, interval_means, snapshots, *, spec, reference_ellipsoid
):
    """Compare against supplied interval means and distinct midpoint snapshots.

    Parameters
    ----------
    monthly : iterable
        Ordered (label, coverage, effective_epoch, model) rows. Coverage
        is an actual pair of scalar Epoch endpoints, not the nominal
        calendar month. The effective epoch need not be its midpoint
        but must lie in the half-open window. A missing solution has
        model and epoch None; its declared intended window may be
        retained or absent.
    interval_means : iterable
        (label, coverage, kind, model) rows with kind 'interval-mean'.
        Supply an independently assembled analytic mean over the
        explicitly declared full coverage, not an instantaneous value.
        A gap has kind and model None.
    snapshots : iterable
        (label, epoch, kind, model) rows with kind 'instantaneous' at
        the actual interval midpoint. A gap has epoch, kind and model
        None. All three inputs must explicitly list the same labels.
    spec : _ComparisonSpecification
        Common GM, expansion radius, body, frame, tide convention,
        normalisation, degree band, reference ellipsoid and complete
        support declaration, as for the existing model pair comparison.
        Every supplied model must cover the selected band; original
        bands may differ. No coefficients are padded or inferred.
    reference_ellipsoid : Ellipsoid
        The matching explicitly declared comparison reference surface.

    Yields
    ------
    _MonthlyResidual
        Original dated evidence and specification, with separate
        mean_comparison and midpoint_comparison where available.
        Each comparison retains both aligned models and the signed
        monthly-minus-reference coefficient residual, dimensionless
        in the common expansion basis. Separate marginal errors on
        the operands are retained; residual covariance is not inferred.

    Notes
    -----
    Exact Epoch endpoints of monthly and mean coverage must match.
    All supplied time declarations use a common scale; the midpoint
    is tested in elapsed SI nanoseconds using released Epoch arithmetic,
    including UTC leap seconds. An odd-nanosecond duration has no
    representable exact midpoint at this resolution. No calendar-month
    inference, midpoint substitution for a missing mean, averaging of
    snapshots, interpolation, extrapolation, or time-weight inference.
    The caller owns the actual solution's averaging convention and the
    independent temporal assembly, including the declared year/epoch
    conversion; a window label alone cannot establish that equivalence.

    Examples
    --------
    >>> from thegeodesy import u
    >>> e = Ellipsoid("S", "Earth", 2*u.m, 0)
    >>> a = GravityModel(name="monthly", body="Earth", frame="F",
    ...     tide_system="zero-tide", gm=4*u.m**3/u.s**2, radius=2*u.m,
    ...     coefficients=Harmonics([3], [0]))
    >>> b = replace(a, name="mean", coefficients=Harmonics([2], [0]))
    >>> spec = _ComparisonSpecification(a.gm, a.radius, "Earth", "F",
    ...     "zero-tide", "4pi", 0, 0, e, (True, True))
    >>> lo, hi = Epoch(2451545, scale="tt"), Epoch(2451547, scale="tt")
    >>> result, = _monthly_residuals(
    ...     [("A", (lo, hi), lo, a)], [("A", (lo, hi), "interval-mean", b)],
    ...     [("A", None, None, None)], spec=spec, reference_ellipsoid=e)
    >>> result.mean_comparison.residual.coefficients.cosine.tolist()
    [1.0]
    >>> result.midpoint_comparison is None
    True
    """
    if not isinstance(spec, _ComparisonSpecification) or not isinstance(
        reference_ellipsoid, Ellipsoid
    ):
        raise TypeError("Expected explicit comparison specification and ellipsoid")
    if (
        reference_ellipsoid != spec.ellipsoid
        or reference_ellipsoid.body != spec.body
        or spec.normalisation != "4pi"
        or not all(isinstance(s, str) and s.strip() for s in (spec.body, spec.frame))
        or spec.tide_system not in ("zero-tide", "mean-tide", "tide-free")
        or len(spec.complete) != 2
        or any(flag is not True for flag in spec.complete)
    ):
        raise ValueError("Invalid or incomplete declared comparison reference")
    _range(spec.min_degree, spec.max_degree, 0, 2190)

    months = _by_label(monthly)
    means = _by_label(interval_means)
    instants = _by_label(snapshots)
    if set(months) != set(means) or set(months) != set(instants):
        raise ValueError("Explicit matching month labels required")

    scale = None

    def epoch(value):
        nonlocal scale
        if not isinstance(value, Epoch) or value.shape != ():
            raise ValueError("Expected scalar declared epoch")
        if scale is None:
            scale = value.scale, value.leap_seconds_sha256
        if (value.scale, value.leap_seconds_sha256) != scale:
            raise ValueError("Incompatible epoch scales or leap-second tables")
        return value

    def window(value):
        if value is None:
            return None
        if not isinstance(value, (tuple, list)) or len(value) != 2:
            raise ValueError("Expected coverage endpoint pair")
        lo, hi = map(epoch, value)
        if not lo < hi or int((hi - lo).nanoseconds) <= 0:
            raise ValueError("Expected positive coverage duration")
        return lo, hi

    def validate(model):
        if model is None:
            return
        if (
            not isinstance(model, GravityModel)
            or (model.body, model.frame, model.tide_system)
            != (spec.body, spec.frame, spec.tide_system)
            or model.first_degree > spec.min_degree
            or model.degree < spec.max_degree
            or (
                model.source
                and any("omitted" in note.lower() for note in model.source.notes)
            )
        ):
            raise ValueError("Incompatible reference or unavailable degree support")

    def compare(model, background):
        if model is None or background is None:
            return None
        _, _, (a, b) = _specified_pair(
            model, background, spec, reference_ellipsoid=reference_ellipsoid
        )
        with np.errstate(over="ignore", invalid="ignore"):
            c = a.coefficients.cosine - b.coefficients.cosine
            s = a.coefficients.sine - b.coefficients.sine
        if not np.isfinite(c).all() or not np.isfinite(s).all():
            raise ValueError("Unrepresentable monthly coefficient residual")
        return _MonthlyPair(
            a,
            b,
            replace(
                a,
                name=f"{a.name} minus {b.name}",
                source=None,
                errors={},
                coefficients=Harmonics(c, s),
            ),
        )

    for label, (coverage, effective, solution) in months.items():
        mean_window, mean_kind, mean = means[label]
        midpoint, snapshot_kind, snapshot = instants[label]
        coverage, mean_window = window(coverage), window(mean_window)
        if solution is None:
            if effective is not None:
                raise ValueError("Monthly gap cannot have an effective epoch")
        elif coverage is None or not coverage[0] <= epoch(effective) < coverage[1]:
            raise ValueError("Effective epoch outside actual coverage")
        if mean is None:
            if mean_kind is not None:
                raise ValueError("Mean gap cannot have a field kind")
        elif mean_window is None or mean_kind != "interval-mean":
            raise ValueError("Require supplied analytic interval mean coverage")
        if coverage is not None and mean_window is not None and coverage != mean_window:
            raise ValueError("Interval mean coverage differs from monthly coverage")

        if snapshot is None:
            if midpoint is not None or snapshot_kind is not None:
                raise ValueError("Snapshot gap cannot have an epoch or field kind")
        else:
            support = coverage if coverage is not None else mean_window
            if snapshot_kind != "instantaneous" or support is None:
                raise ValueError("Require instantaneous snapshot and midpoint support")
            lo, hi = support
            duration = int((hi - lo).nanoseconds)
            elapsed = int((epoch(midpoint) - lo).nanoseconds)
            if duration != 2 * elapsed:
                raise ValueError(
                    "Snapshot is not the elapsed-time midpoint of coverage"
                )

        for value in (solution, mean, snapshot):
            validate(value)
        yield _MonthlyResidual(
            label,
            coverage,
            effective,
            solution,
            mean_window,
            mean,
            midpoint,
            snapshot,
            spec,
            compare(solution, mean),
            compare(solution, snapshot),
        )
