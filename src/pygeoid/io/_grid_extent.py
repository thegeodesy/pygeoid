"""Explicit node/centre grid extent and bounded block sampling."""

from ._grid_axes import _grid_axes
from ._grid_nodes import _grid_nodes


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
):
    """Keep requested bounds separate from the actual sampled axes."""
    axes = _grid_axes(
        west,
        east,
        south,
        north,
        dx,
        dy,
        latitude_order=latitude_order,
        endpoint=endpoint,
        seam=seam,
        wrap=wrap,
        max_nodes=max_nodes,
        registration=registration,
    )
    return (
        axes.requested,
        axes,
        _grid_nodes(axes, height, block_size=block_size, mask=mask),
    )
