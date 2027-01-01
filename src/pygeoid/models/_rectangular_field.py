"""Bounded paired sampling of explicit rectangular geographic axes."""

import numpy as np
from thegeodesy import u
from thegeodesy.fields import FieldSites
from thegeodesy.geometry import paired_sites
from thegeodesy.metrology import magnitude_in

from ._site_field import _site_field


def _rectangular_field(
    model,
    latitude,
    longitude,
    height,
    *,
    ellipsoid,
    frame,
    epoch,
    tide_system,
    mask,
    block_size,
):
    """Yield row-major node IDs, samples and masks without a full mesh."""

    def values(quantity, unit):
        raw = magnitude_in(quantity, unit)
        if np.ma.is_masked(raw) or np.asarray(raw).dtype.kind not in "fiu":
            raise ValueError("Expected unmasked real coordinates")
        return np.asarray(raw)

    y = values(latitude, u.deg)
    x = values(longitude, u.deg)
    h = values(height, u.m)
    if (
        y.ndim != 1
        or x.ndim != 1
        or not y.size
        or not x.size
        or h.shape not in ((), (len(y), len(x)))
        or type(block_size) is not int
        or block_size <= 0
    ):
        raise ValueError("Invalid rectangular geometry")
    if np.ma.is_masked(mask):
        raise ValueError("Ambiguous grid mask")
    mask = np.asarray(mask)
    if mask.dtype != bool or mask.shape != (len(y), len(x)):
        raise ValueError("Invalid grid mask")
    for start in range(0, len(y) * len(x), block_size):
        ids = np.arange(start, min(start + block_size, len(y) * len(x)))
        i, j = np.divmod(ids, len(x))
        ht = np.full(ids.shape, h) if h.ndim == 0 else h[i, j]
        labels = tuple(map(str, ids))
        points = paired_sites(
            labels,
            y[i] * u.deg,
            x[j] * u.deg,
            ht * u.m,
            ellipsoid=ellipsoid,
            frame=frame,
            epoch=epoch,
        )
        sites = FieldSites(dict(zip(labels, points, strict=True)))
        output, missing = _site_field(
            model,
            sites,
            tide_system=tide_system,
            mask=mask[i, j],
            block_size=block_size,
        )
        yield ids, output, missing
