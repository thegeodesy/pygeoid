"""Caller-supplied raster identity and explicit registered samples."""

from ._topography_nodes import _registered_samples


def _topography_grid(
    bounds,
    spacing,
    heights,
    blocks,
    *,
    registration,
    vertical_reference,
    seam,
    missing,
    source_identity,
):
    """Yield original source identity alongside sampled blocks, heights and masks."""
    if not isinstance(source_identity, str) or not source_identity.strip():
        raise ValueError("Explicit raster source identity required")
    for block, values, mask in _registered_samples(
        bounds,
        spacing,
        heights,
        blocks,
        registration=registration,
        vertical_reference=vertical_reference,
        seam=seam,
        missing=missing,
    ):
        yield source_identity, block, values, mask
