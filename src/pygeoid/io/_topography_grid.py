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


def _verified_topography_grid(
    dataset,
    path,
    decode,
    blocks,
    *,
    bounds,
    spacing,
    registration,
    vertical_reference,
    seam,
    source_limit,
):
    """Sample a pinned local raster on explicitly registered grid blocks.

    The caller supplies a Dataset, a local original file and its format
    decoder. The decoder receives the verified bounded byte snapshot
    (rather than the original filename) and returns (heights, missing,
    vertical_reference). Heights must be length quantities and missing
    must be a separate boolean nodata mask. Bounds, spacing and
    registration are explicit raster metadata, not inferred from the
    evaluation block centres. The decoded vertical reference must match
    the supplied reference; only geoid-relative raster heights are
    supported by the sampler.

    The source identity is the SHA-256 of the verified original raster.
    Return the same block objects, including IDs, unwrapped longitude and
    any original evaluation heights. Sampled terrain heights remain
    separate and must not silently become ellipsoidal evaluation heights.
    No extraction, download or format inference is performed.
    """
    from ._verified_coefficients import _verified_coefficients

    if vertical_reference != "geoid":
        raise ValueError("Expected geoid-relative terrain heights")
    with _verified_coefficients(
        dataset, path, source_limit=source_limit, content_limit=source_limit
    ) as (stream, source, _, _):
        heights, missing, declared_reference = decode(stream)
        if declared_reference != vertical_reference:
            raise ValueError("Mismatched raster vertical reference")
        yield from _topography_grid(
            bounds,
            spacing,
            heights,
            blocks,
            registration=registration,
            vertical_reference=vertical_reference,
            seam=seam,
            missing=missing,
            source_identity=source,
        )
