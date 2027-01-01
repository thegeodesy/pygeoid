"""Signed inverse-load coefficient and angular site responses."""

from typing import NamedTuple

import numpy as np
from thegeodesy import earth, u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.metrology import Quantity
from thegeodesy.numerics import Harmonics

from pygeoid.models._harmonic_heights import _harmonic_heights


class _WaterResponses(NamedTuple):
    coefficients: object
    ids: tuple[str, ...]
    mask: np.ndarray
    active_ids: tuple[str, ...]
    heights: Quantity | None
    sphere: Ellipsoid


def _water_responses(
    cosine,
    sine,
    k_prime,
    latitude,
    longitude,
    *,
    sphere,
    mean_density,
    density,
    frame,
    normalisation,
    degree_zero,
    degree_one,
    observed_degrees,
    ids,
    mask,
    block_size,
):
    """Propagate supplied signed measurements to inverse load heights.

    Coefficients and Love numbers are dimensionless measurements in the
    released metrology API; shared Source identities denote the same error
    directions. The caller declares the matched sphere, low-degree
    policies, frame, normalisation and observed degrees. Returned
    coefficient measurements are in metres and retain degree support.
    Site measurements represent only the observed, included band and
    contain active IDs in original order; absent sites retain a separate
    mask, not a measured zero. No uncertainty is inferred for missing
    degrees. An entirely masked site set yields no site measurement.
    """
    if not hasattr(earth, "surface_load_coefficient_responses"):
        raise NotImplementedError(
            "Load coefficient responses require thegeodesy 0.0.22"
        )
    if not isinstance(sphere, Ellipsoid) or sphere.flattening != 0:
        raise ValueError("Specify a matched spherical reference surface")
    coefficients = earth.surface_load_coefficient_responses(
        cosine,
        sine,
        radius=sphere.semi_major_axis,
        mean_density=mean_density,
        density=density,
        k_prime=k_prime,
        frame=frame,
        normalisation=normalisation,
        degree_zero=degree_zero,
        degree_one=degree_one,
        observed_degrees=observed_degrees,
        inverse=True,
    )
    if not coefficients.observed_degrees.any():
        raise ValueError("No observed included degree")
    c, s = coefficients.cosine, coefficients.sine
    labels, nominal, missing = _harmonic_heights(
        Harmonics(c.nominal.m_as(u.m), s.nominal.m_as(u.m)),
        latitude,
        longitude,
        unit=u.m,
        ids=ids,
        missing=mask,
        block_size=block_size,
    )
    active = tuple(
        key for key, omitted in zip(labels, missing, strict=True) if not omitted
    )
    heights = None
    if active:
        responses = {}
        cr, sr = c.responses, s.responses
        for source in dict.fromkeys((*cr, *sr)):
            a, b = cr.get(source), sr.get(source)
            width = (a if a is not None else b).shape[1]
            cols = []
            for j in range(width):
                hc = (
                    np.zeros(c.nominal.size) if a is None else a[:, j].toarray().ravel()
                )
                hs = (
                    np.zeros(s.nominal.size) if b is None else b[:, j].toarray().ravel()
                )
                _, change, _ = _harmonic_heights(
                    Harmonics(hc, hs),
                    latitude,
                    longitude,
                    unit=u.m,
                    ids=labels,
                    missing=missing,
                    block_size=block_size,
                )
                cols.append(change.m_as(u.m)[~missing])
            responses[source] = np.column_stack(cols)
        heights = Quantity.from_responses(nominal[~missing], responses)
    return _WaterResponses(coefficients, labels, missing, active, heights, sphere)
