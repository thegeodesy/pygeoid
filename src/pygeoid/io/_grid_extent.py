"""Explicit node/centre grid extent and bounded block sampling."""

import numpy as np

from ._grid_axes import _GridAxes
from ._grid_nodes import _grid_nodes
from ._grid_request import GridRequest


def _grid_extent(
    west,
    east,
    south,
    north,
    dx,
    dy,
    *,
    registration,
    latitude_order,
    endpoint,
    seam,
    wrap,
    max_nodes,
    height,
    block_size,
    mask=None,
    stored_axes=None,
):
    """Keep requested bounds separate from the actual sampled axes.

    To reconstruct a captured grid, supply its original bounds, spacing and
    registration choices, plus stored_axes (the stored ordered degree vectors
    and requested and unwrapped sampled limits). Require an exact match
    with the regenerated binary64 coordinates before yielding any blocks.
    """
    request = GridRequest(
        west=west,
        east=east,
        south=south,
        north=north,
        step=(dx, dy),
        latitude_order=latitude_order,
        endpoint=endpoint,
        seam=seam,
        wrap=wrap,
        max_nodes=max_nodes,
        registration=registration,
    )
    axes = _GridAxes(
        request.requested,
        request.longitude.copy(),
        request.latitude.copy(),
        request.sampled_unwrapped,
    )
    if stored_axes is not None:
        if not isinstance(stored_axes, _GridAxes):
            raise TypeError("Expected stored grid axes")
        if (
            tuple(stored_axes.requested) != axes.requested
            or tuple(stored_axes.sampled_unwrapped) != axes.sampled_unwrapped
        ):
            raise ValueError("Stored grid bounds mismatch")
        for observed, expected in (
            (stored_axes.longitude, axes.longitude),
            (stored_axes.latitude, axes.latitude),
        ):
            if (
                hasattr(observed, "units")
                or np.ma.is_masked(observed)
                or np.asarray(observed).dtype.kind not in "fiu"
                or not np.array_equal(observed, expected)
            ):
                raise ValueError("Stored grid axes mismatch")
    return (
        axes.requested,
        axes,
        _grid_nodes(axes, height, block_size=block_size, mask=mask),
    )
