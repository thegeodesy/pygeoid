"""Evaluate a caller-specified inverse load at paired angular sites."""

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in
from thegeodesy.numerics import synthesis

from ._gravity import _ids
from ._water_height import _water_height


def _water_field(model, latitude, longitude, *, ids, mask, block_size, **load):
    """Return selected reference identity, labelled water heights and mask."""
    identity, h = _water_height(model, **load)
    y, x = (magnitude_in(q, u.rad) for q in (latitude, longitude))
    ids = _ids(ids)
    missing = np.asarray(mask)
    if (
        np.shape(y) != (len(ids),)
        or np.shape(x) != np.shape(y)
        or np.ma.is_masked(mask)
        or missing.dtype != bool
        or missing.shape != np.shape(y)
    ):
        raise ValueError("Invalid water field support")
    return (
        identity,
        ids,
        np.where(missing, np.nan, synthesis(h, y, x, block_size=block_size)) * u.m,
        missing.copy(),
    )
