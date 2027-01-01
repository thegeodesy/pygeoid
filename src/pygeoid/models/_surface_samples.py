"""Angular sampling of labelled scalar surfaces."""

import numpy as np
from thegeodesy.metrology import magnitude_in, u
from thegeodesy.numerics import Harmonics, synthesis

from ._gravity import _ids


def _surface_samples(
    coefficients, latitude, longitude, unit, target, ids, missing, block_size
):
    """Scale a height or density field once, without gravity or distance factors."""
    if not isinstance(coefficients, Harmonics) or coefficients.degree > 2190:
        raise ValueError("Surface synthesis supports degrees through 2190")
    if not isinstance(unit, u.Unit):
        raise TypeError("Expected a coefficient unit")
    ids = _ids(ids)
    scale = magnitude_in(1 * unit, target)
    y, x = (magnitude_in(q, u.rad) for q in (latitude, longitude))
    mask = np.asarray(missing)
    if (
        np.shape(y) != (len(ids),)
        or np.shape(x) != np.shape(y)
        or np.ma.is_masked(missing)
        or mask.shape != np.shape(y)
        or mask.dtype != bool
    ):
        raise ValueError("Invalid labelled angular samples")
    with np.errstate(over="raise", invalid="raise"):
        values = synthesis(coefficients, y, x, block_size=block_size) * scale
        mean = coefficients.cosine[0] * scale
    return ids, np.where(mask, np.nan, values) * target, mask.copy(), mean * target
