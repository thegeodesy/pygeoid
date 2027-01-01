"""Signed water-height responses under an explicit monthly reference."""

from numbers import Real
from typing import NamedTuple

import numpy as np
from thegeodesy import earth, u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.metrology import Quantity

from pygeoid.models._gravity import _ids
from pygeoid.models._low_degree import _valid_month
from pygeoid.models._model import GravityModel, _label
from pygeoid.models._monthly_mean import _monthly_mean

from ._water_responses import _water_responses, _WaterResponses


class _ReferencedWaterMonth(NamedTuple):
    month: object
    anomaly: tuple[Quantity, Quantity] | None
    water: _WaterResponses | None


class _WaterReference(NamedTuple):
    reference_identity: str
    reference: tuple
    reference_measurements: tuple[Quantity, Quantity]
    months: tuple[_ReferencedWaterMonth, ...]
    active_ids: tuple[tuple[object, str], ...]
    heights: Quantity | None

    def covariance(self, *, known_only=False):
        """Joint active month/site covariance in m², in active_ids order."""
        if self.heights is None:
            return None
        return self.heights.covariance(self.heights, known_only=known_only)


def _flags(value, length):
    if np.ma.isMaskedArray(value) or hasattr(value, "units"):
        raise ValueError("Expected unmasked Boolean flags")
    flags = tuple(value)
    if len(flags) != length or not all(isinstance(v, (bool, np.bool_)) for v in flags):
        raise ValueError("Expected one Boolean flag per declared item")
    return np.asarray(flags, dtype=bool)


def _measurements(model, cosine, sine, degree_support, zonal):
    result = []
    for q, nominal, blocked in (
        (cosine, model.coefficients.cosine, ~degree_support),
        (sine, model.coefficients.sine, ~degree_support | zonal),
    ):
        if not isinstance(q, Quantity):
            raise TypeError("Supply explicit coefficient measurements")
        q = q.to(u.dimensionless)
        if not np.array_equal(q.nominal.magnitude, nominal):
            raise ValueError("Coefficient measurement does not match monthly model")
        if np.any(nominal[blocked] != 0) or any(
            response[blocked].count_nonzero() for response in q.responses.values()
        ):
            raise ValueError(
                "Unobserved or inactive sine coefficient has data or modes"
            )
        result.append(q)
    return tuple(result)


def _reference_channel(measured, live, weights, nominal_reference, anomalies):
    """Centre signed responses before reference subtraction.

    Nominals come from the existing compensated monthly mean, not from
    arithmetic on potentially large backgrounds. Arithmetic on zero
    nominal metrology vectors retains the signed and unknown source bases.
    A common mode cancels before multiplying by normalised weights.
    """
    zero = np.zeros_like(nominal_reference) * u.dimensionless
    modes = {
        key: Quantity.from_responses(zero, measured[key].responses) for key in live
    }
    # Match the nominal mean's entry-wise centre closest to zero.
    # If a source is absent from any baseline month, zero already
    # lies in its range. Keep the coefficient-by-mode matrices sparse.
    active = [modes[k].responses for k, w in zip(live, weights, strict=True) if w > 0]
    anchors = {}
    for source, matrix in active[0].items():
        low = high = matrix
        for monthly in active[1:]:
            if source not in monthly:
                break
            low = low.minimum(monthly[source])
            high = high.maximum(monthly[source])
        else:
            anchors[source] = low.maximum(0) + high.minimum(0)
    anchor = Quantity.from_responses(zero, anchors)
    centred = {key: modes[key] - anchor for key in live}

    # Recover the rounding error of each addition (TwoSum) so that
    # opposing signed effects do not erase a third, smaller response.
    offset = lost = Quantity.exact(zero)
    for key, weight in zip(live, weights, strict=True):
        if weight > 0:
            term = centred[key] * weight
            updated = offset + term
            part = updated - offset
            lost = lost + ((offset - (updated - part)) + (term - part))
            offset = updated
    offset = offset + lost
    reference = Quantity.from_responses(
        nominal_reference * u.dimensionless, (anchor + offset).responses
    )
    residual = {
        key: Quantity.from_responses(
            anomalies[key] * u.dimensionless, (centred[key] - offset).responses
        )
        for key in live
    }
    return reference, residual


def _water_reference(
    rows,
    latitude,
    longitude,
    *,
    reference_identity,
    complete,
    gap_policy,
    k_prime,
    sphere,
    mean_density,
    density,
    frame,
    normalisation,
    degree_zero,
    degree_one,
    observed_degrees,
    ids,
    block_size,
):
    """Evaluate water-height anomalies and shared responses across months.

    Parameters
    ----------
    rows : iterable of tuple
        (month, aligned complete GravityModel, reference weight, cosine
        Quantity, sine Quantity, site mask). The measurements represent
        the original monthly dimensionless potential coefficients and
        explicitly identified signed sources. A gap has no model,
        measurements or mask and weight zero. Zero-weight observed months
        retain anomalies but do not enter the reference.
    latitude, longitude : pint.Quantity
        Paired geocentric latitude and east longitude at labelled sites.
    reference_identity : str
        Identity of the explicitly weighted reference period.
    complete : bool
        Caller assertion of complete declared coefficient support.
    gap_policy : {'skip', 'reject'}
        Explicit missing-month policy for the existing monthly reference.
    k_prime : Quantity or array-like
        One common potential Love-number series passed to every inverse.
        A Quantity retains shared sources, including coefficient sources.
        Plain values are exact as in the existing inverse-load adapter.
    sphere, mean_density, density, frame, normalisation,
        degree_zero, degree_one, observed_degrees, ids, block_size
        Explicit matched-sphere inverse-load conventions and site support,
        as in the existing water-response adapter. Observed flags refer to
        the source degrees. Requested low-degree exclusions are then
        removed from inverse inputs, including their responses.

    Returns
    -------
    _WaterReference
        Existing monthly-reference result, its measured coefficient modes,
        original-order monthly referenced coefficients and inverse results,
        and joint active month/site measurement in metres. Gaps remain
        None; masked site and degree support is reported separately.
        covariance() yields dense covariance on active IDs only, in m².
        Unknown shared sources remain unknown, unless the caller explicitly
        requests known_only. No dense covariance is allocated by default.

    Notes
    -----
    Reference subtraction precedes inversion. Source degrees declared
    unobserved must contain zero placeholders and no signed modes.
    Observed degrees excluded by inverse policy retain their referenced
    coefficients but contribute neither height nor response to the inverse.
    Love-number responses act on the referenced nominal anomaly; the same
    Love measurement and source basis are reused for every live month.
    Requires the optional published inverse-load responses in
    thegeodesy 0.0.22; no substitute is inferred on older versions.
    """
    if not hasattr(earth, "surface_load_coefficient_responses"):
        raise NotImplementedError(
            "Load coefficient responses require thegeodesy 0.0.22"
        )
    _label(reference_identity)
    ids = _ids(ids)
    if (
        complete is not True
        or not isinstance(sphere, Ellipsoid)
        or sphere.flattening != 0
        or frame is None
        or normalisation != "4pi"
        or degree_zero not in ("include", "exclude")
        or degree_one not in ("include", "exclude")
    ):
        raise ValueError("Expected explicit matching load convention")
    rows = tuple(rows)
    models, inputs = [], {}
    flags = None
    for month, model, weight, cosine, sine, mask in rows:
        if not _valid_month(month):
            _label(month)
        if month in inputs:
            raise ValueError("Duplicate month")
        if model is None:
            if (
                any(q is not None for q in (cosine, sine, mask))
                or not isinstance(weight, Real)
                or isinstance(weight, (bool, np.bool_))
                or weight != 0
            ):
                raise ValueError("Gap month cannot carry measurements, mask or weight")
            inputs[month] = None
        else:
            if (
                not isinstance(model, GravityModel)
                or model.body != sphere.body
                or model.frame != frame
                or model.radius != sphere.semi_major_axis
                or model.first_degree != 0
            ):
                raise ValueError("Expected matched spherical monthly model")
            if flags is None:
                flags = _flags(observed_degrees, model.degree + 1)
            elif flags.size != model.degree + 1:
                raise ValueError("Inconsistent represented degrees")
            degrees = np.repeat(
                np.arange(model.degree + 1), np.arange(1, model.degree + 2)
            )
            zonal = np.arange(model.degree + 1)
            zonal = zonal * (zonal + 1) // 2
            zonal_mask = np.zeros(degrees.shape, dtype=bool)
            zonal_mask[zonal] = True
            inputs[month] = (
                _measurements(model, cosine, sine, flags[degrees], zonal_mask),
                _flags(mask, len(ids)),
            )
        models.append((month, model, weight))
    reference = _monthly_mean(models, gap_policy=gap_policy, include_outside=True)
    live, weights, ref, diffs, _ = reference
    included = flags.copy()
    if degree_zero == "exclude":
        included[0] = False
    if ref.degree and degree_one == "exclude":
        included[1] = False
    keep = np.repeat(included, np.arange(1, ref.degree + 2)).astype(float)
    reference_c, residual_c = _reference_channel(
        {key: inputs[key][0][0] for key in live},
        live,
        weights,
        ref.coefficients.cosine,
        {key: m.coefficients.cosine for key, m in diffs if m is not None},
    )
    reference_s, residual_s = _reference_channel(
        {key: inputs[key][0][1] for key in live},
        live,
        weights,
        ref.coefficients.sine,
        {key: m.coefficients.sine for key, m in diffs if m is not None},
    )
    months, active_ids, measurements = [], [], []
    for key, anomaly in diffs:
        if anomaly is None:
            months.append(_ReferencedWaterMonth(key, None, None))
            continue
        c, s = residual_c[key], residual_s[key]
        result = _water_responses(
            c * keep,
            s * keep,
            k_prime,
            latitude,
            longitude,
            sphere=sphere,
            mean_density=mean_density,
            density=density,
            frame=frame,
            normalisation=normalisation,
            degree_zero=degree_zero,
            degree_one=degree_one,
            observed_degrees=flags,
            ids=ids,
            mask=inputs[key][1],
            block_size=block_size,
        )
        months.append(_ReferencedWaterMonth(key, (c, s), result))
        if result.heights is not None:
            active_ids.extend((key, site) for site in result.active_ids)
            measurements.extend(
                result.heights[i] for i in range(len(result.active_ids))
            )
    return _WaterReference(
        reference_identity,
        reference,
        (reference_c, reference_s),
        tuple(months),
        tuple(active_ids),
        None if not measurements else Quantity.stack(measurements),
    )
