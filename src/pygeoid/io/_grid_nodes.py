"""Bounded row-major blocks from explicit regular grid axes."""

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in

from ._grid_axes import _GridAxes


def _grid_nodes(axes, height, *, block_size, mask=None):
    """Yield labelled geographic nodes in bounded row-major blocks.

    Angles are in degrees, with requested and unwrapped longitudes
    separate. Heights are in metres. The physical ID identifies both
    copies of a repeated longitude seam on the same row.
    """
    if not isinstance(axes, _GridAxes) or type(block_size) is not int or block_size < 1:
        raise ValueError("Expected grid axes and positive block size")
    ny, nx = len(axes.latitude), len(axes.longitude)
    h = magnitude_in(height, u.m)
    if (
        np.ma.is_masked(h)
        or np.asarray(h).dtype.kind not in "fiu"
        or np.shape(h) not in ((), (ny, nx))
    ):
        raise ValueError("Invalid grid height")
    if mask is not None and (
        np.ma.is_masked(mask)
        or np.asarray(mask).dtype != bool
        or np.shape(mask) != (ny, nx)
    ):
        raise ValueError("Invalid grid mask")
    if mask is not None:
        mask = np.asarray(mask)
    w, e, *_ = axes.sampled_unwrapped
    seam = e - w == 360
    for start in range(0, nx * ny, block_size):
        flat = np.arange(start, min(start + block_size, nx * ny))
        i, j = np.divmod(flat, nx)
        heights = np.full(flat.shape, h) if np.ndim(h) == 0 else h[i, j]
        if not np.isfinite(heights).all():
            raise ValueError("Nonfinite grid height")
        lon = axes.longitude[j]
        # Use the expected arc to select the winding, retaining the exact
        # sampled endpoints instead of taking a second floating remainder.
        expected = w + (e - w) * j / max(nx - 1, 1)
        unwrapped = lon + 360 * np.rint((expected - lon) / 360)
        unwrapped[j == 0] = w
        unwrapped[j == nx - 1] = e
        physical = i * nx + np.where(seam & (j == nx - 1), 0, j)
        yield dict(
            ids=flat,
            latitude=axes.latitude[i] * u.deg,
            longitude=lon * u.deg,
            unwrapped=unwrapped * u.deg,
            height=heights * u.m,
            missing=np.zeros(flat.size, bool) if mask is None else mask[i, j],
            physical_id=physical,
        )
