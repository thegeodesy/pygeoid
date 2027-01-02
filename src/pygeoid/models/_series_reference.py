"""Reference periods for dated monthly solutions and their signed responses."""

from dataclasses import dataclass, replace
from math import fsum

import numpy as np
from scipy.sparse import csr_matrix
from thegeodesy.data import ObservationVector
from thegeodesy.metrology import Quantity

from ._external_monthly_reference import _external_monthly_reference
from ._model import GravityModel, _label
from ._monthly_mean import _monthly_mean
from ._monthly_series import MonthlyGravitySeries, _month_index


def _id(month):
    return f"{month[0]:04d}-{month[1]:02d}"


def _centred(values, weights):
    """Remove a weighted reference without rounding away small contrasts."""
    active = weights > 0
    sample = values[active]
    anchor = np.clip(0.0, sample.min(), sample.max())
    offset = fsum((sample - anchor) * weights[active])
    return anchor + offset, (values - anchor) - offset


def _remove_reference(q, weights):
    """Apply the same centred sum to nominal values and signed source columns."""
    unit = q.nominal.units
    mean, residual = _centred(q.nominal.magnitude, weights)
    mean_modes = {}
    residual_modes = {}
    for source, matrix in q.responses.items():
        # Only columns with an actual response need processing. Keep the
        # original width so other measurements can share this same basis.
        active = np.unique(matrix.indices)
        if not active.size:
            continue
        columns = matrix[:, active].toarray()
        reference = np.empty((1, len(active)))
        for j, values in enumerate(columns.T):
            reference[0, j], columns[:, j] = _centred(values, weights)

        for data, target in ((reference, mean_modes), (columns, residual_modes)):
            i, j = np.nonzero(data)
            target[source] = csr_matrix(
                (data[i, j], (i, active[j])), shape=(len(data), matrix.shape[1])
            )
    return (
        Quantity.from_responses(mean * unit, mean_modes),
        Quantity.from_responses(residual * unit, residual_modes),
    )


@dataclass(frozen=True, slots=True, eq=False)
class _SeriesReference:
    """Reference field, original series and aligned anomaly series.

    Attributes
    ----------
    mean : GravityModel
        Common aligned coefficient reference. Computed mean errors are
        not inferred from marginal model errors.
    anomalies : MonthlyGravitySeries
        Monthly-minus-mean models at the unchanged coverage and effective
        epochs, including the original gaps.
    ids : tuple of str
        Live nominal month IDs, in chronological series order (YYYY-MM).
    weights : tuple of float or None
        Normalised mean weights on `ids`, zero outside the reference.
        None for a supplied reference independent of the averaging operator.
    responses : tuple
        Each live residual's signed response to each column of `ids`.
        Gaps have None. For a supplied reference there is additionally a
        final column for its coefficient response, always -1 for live rows.
    reference_months : tuple or None
        Inclusive nominal month bounds for a computed reference.
    reference_identity : str or None
        Explicit source identity for a supplied reference instead.
    weighting, gap_policy : str or None
        Declared policy for a computed reference.
    original : MonthlyGravitySeries
        Original models, including marginal source error channels.
    """

    original: MonthlyGravitySeries
    mean: GravityModel
    anomalies: MonthlyGravitySeries
    ids: tuple[str, ...]
    weights: tuple[float, ...] | None
    responses: tuple
    reference_months: tuple | None
    reference_identity: str | None
    weighting: str | None
    gap_policy: str | None

    def remove_observations(self, observations, *, supplied_mean=None):
        """Apply the same reference operator to measured monthly scalars.

        Parameters
        ----------
        observations : ObservationVector
            Monthly measurements on exactly the live model IDs (YYYY-MM).
            Order may differ; retain the input order, masks, units and signed
            responses. A masked observation at positive reference weight
            is rejected rather than silently changing the common support.
        supplied_mean : Quantity, optional
            Independently supplied scalar reference for a supplied model
            reference. Its uncertainty may explicitly share source identities
            with observations. Not allowed for the internally computed mean.

        Returns
        -------
        mean : Quantity
            Reference measurement in the observation unit.
        anomalies : ObservationVector
            Monthly-minus-reference in input order, with signed first-order
            responses. Removing the same stochastic mean produces correlated
            residuals; the mean is not an independent error per month.
        """
        if not isinstance(observations, ObservationVector) or set(
            observations.ids
        ) != set(self.ids):
            raise ValueError("Expected precisely the live monthly observation IDs")
        ordered = observations.take(self.ids, require_all=True)
        q = ordered.values
        unit = q.nominal.units
        if self.weights is None:
            if (
                not isinstance(supplied_mean, Quantity)
                or supplied_mean.nominal.shape != ()
            ):
                raise ValueError("Supply a separate scalar measured reference")
            mean = supplied_mean.to(unit)
            values = q - Quantity.stack(mean for _ in self.ids)
        else:
            if supplied_mean is not None:
                raise ValueError(
                    "Computed mean cannot be replaced by a supplied reference"
                )
            w = np.array(self.weights)
            if np.any(w[np.asarray(ordered.mask)] > 0):
                raise ValueError("Masked reference observations change common support")
            mean, values = _remove_reference(q, w)
        residual = ObservationVector(self.ids, values, ordered.mask)
        return mean, residual.take(observations.ids, require_all=True)


def _as_series(series, diffs):
    return replace(
        series,
        months=tuple(
            row._replace(model=model)
            for row, (_, model) in zip(series.months, diffs, strict=True)
        ),
    )


def _series_reference(series, *, first, last, weighting, gap_policy):
    lo, hi = _month_index(first), _month_index(last)
    if not _month_index(series.first) <= lo <= hi <= _month_index(series.last):
        raise ValueError("Reference period outside monthly series")
    if weighting not in ("duration", "equal") or gap_policy not in ("reject", "skip"):
        raise ValueError("Explicit reference weight and gap policies required")
    rows = []
    windows = []
    for row in series.months:
        selected = lo <= _month_index(row.month) <= hi
        weight = 0
        if selected:
            if row.model is None:
                if gap_policy == "reject":
                    raise ValueError("Missing month within reference period")
            else:
                start, end = row.coverage
                windows.append((start, end))
                weight = (
                    int((end - start).nanoseconds) if weighting == "duration" else 1
                )
        rows.append((_id(row.month), row.model, weight))
    windows.sort(key=lambda w: w[0])
    if any(a[1] > b[0] for a, b in zip(windows, windows[1:])):
        raise ValueError("Overlapping actual reference support")
    ids, weights, mean, diffs, signed = _monthly_mean(
        rows, gap_policy="skip", include_outside=True
    )
    return _SeriesReference(
        series,
        mean,
        _as_series(series, diffs),
        ids,
        tuple(weights.tolist()),
        tuple(None if q is None else tuple(q.tolist()) for q in signed),
        (first, last),
        None,
        weighting,
        gap_policy,
    )


def _supplied_series_reference(series, reference, *, identity):
    _label(identity)
    paired = _external_monthly_reference(series, reference, reference_complete=True)
    ids = tuple(_id(row.month) for row in paired.rows if row.comparison is not None)
    if not ids:
        raise ValueError("No monthly models for reference comparison")
    diffs = []
    responses = []
    for row in paired.rows:
        key = _id(row.month)
        if row.comparison is None:
            diffs.append((key, None))
            responses.append(None)
            continue
        diffs.append((key, row.comparison.residual))
        q = [0.0] * (len(ids) + 1)
        q[ids.index(key)], q[-1] = 1.0, -1.0
        responses.append(tuple(q))
    return _SeriesReference(
        series,
        paired.selected_reference,
        _as_series(series, diffs),
        ids,
        None,
        tuple(responses),
        None,
        identity,
        None,
        None,
    )
