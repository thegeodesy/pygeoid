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


def _topography_surface(
    bounds,
    spacing,
    heights,
    *,
    registration,
    reference,
    seam,
    missing,
    source_identity,
    surface_kind,
):
    """Construct a scientific ice-surface tile from supplied raster metadata."""
    from pygeoid.models._topography_surface import TopographySurface

    from ._topography_nodes import _topography_nodes

    y, x = _topography_nodes(
        bounds,
        heights.shape,
        spacing,
        registration=registration,
        vertical_reference="geoid",
        seam=seam,
    )
    return TopographySurface(
        y,
        x,
        heights,
        missing,
        registration,
        seam,
        reference,
        source_identity,
        surface_kind,
    )


def _verified_topography_surface(
    dataset,
    path,
    decode,
    *,
    bounds,
    spacing,
    shape,
    registration,
    reference,
    seam,
    surface_kind,
    source_limit,
    cell_limit,
):
    """Load an explicitly selected, bounded ice-surface tile.

    The local original bytes are verified by the existing pinned reader.
    Decode receives its seekable snapshot and returns (heights, nodata
    mask, VerticalReference, surface kind). The claimed datum and Ice
    Surface edition must match exactly.
    Shape, one-arcminute extent and registration are caller-pinned
    metadata, not inferred by interpolation. The caller supplies a
    decoder for the Ice Surface edition, not the Bedrock edition.
    Cell limit bounds the declared tile before calling the decoder; the
    decoder itself must respect it. No model or datum download.
    """
    from ._topography_nodes import _topography_nodes
    from ._verified_coefficients import _verified_coefficients

    if (
        surface_kind != "ice-surface"
        or not isinstance(shape, tuple)
        or len(shape) != 2
        or any(type(n) is not int or n < 2 for n in shape)
        or type(cell_limit) is not int
        or cell_limit < 4
        or shape[0] * shape[1] > cell_limit
        or not callable(decode)
    ):
        raise ValueError("Expected bounded tile geometry")
    # Validate declared registration and extent before decoding.
    _topography_nodes(
        bounds,
        shape,
        spacing,
        registration=registration,
        vertical_reference="geoid",
        seam=seam,
    )
    with _verified_coefficients(
        dataset, path, source_limit=source_limit, content_limit=source_limit
    ) as (stream, source, _, _):
        heights, missing, declared_reference, declared_surface = decode(stream)
        if declared_surface != surface_kind:
            raise ValueError("Mismatched raster surface kind")
        if declared_reference != reference:
            raise ValueError("Mismatched raster vertical reference")
        if heights.shape != shape:
            raise ValueError("Decoded raster shape differs from declared tile")
        return _topography_surface(
            bounds,
            spacing,
            heights,
            registration=registration,
            reference=reference,
            seam=seam,
            missing=missing,
            source_identity=source,
            surface_kind=surface_kind,
        )
