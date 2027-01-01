"""Density on an explicitly prescribed spherical reference, not mass."""

from thegeodesy import u

from ._model import _constant, _label
from ._surface_samples import _surface_samples


def _density_field(
    coefficients,
    latitude,
    longitude,
    *,
    density_unit,
    radius,
    body,
    frame,
    ids,
    mask,
    block_size,
):
    """Evaluate 4pi real density coefficients in kg/m³ on the given sphere."""
    _label(body)
    _label(frame)
    r = _constant(radius, u.m)
    ids, values, missing, mean = _surface_samples(
        coefficients,
        latitude,
        longitude,
        density_unit,
        u.kg / u.m**3,
        ids,
        mask,
        block_size,
    )
    return ids, values, missing, r, body, frame, mean
