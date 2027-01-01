"""Compare labelled terrain and harmonic relief without datum inference."""

from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.geometry import Ellipsoid, geodetic_to_geocentric
from thegeodesy.metrology import Quantity, magnitude_in
from thegeodesy.referencing import Epoch
from thegeodesy.referencing.heights import VerticalReference

from ._gravity import _ids
from ._harmonic_heights import _ReliefBlock
from ._model import ModelSource, _label

# Allow only a few round-off steps when converting angles and reducing
# equivalent longitude conventions, never a grid interpolation tolerance.
_ANGLE_ATOL = 16 * np.finfo(float).eps


class _HeightConvention(NamedTuple):
    ellipsoid: Ellipsoid
    reference: VerticalReference
    frame: str
    latitude_kind: str
    surface: str
    epoch: Epoch | None = None


class _PairedHeights(NamedTuple):
    ids: tuple[str, ...]
    latitude: u.Quantity
    longitude: u.Quantity
    height: Quantity | u.Quantity
    missing: object


class _HeightComparison(NamedTuple):
    ids: tuple[str, ...]
    latitude: u.Quantity
    longitude: u.Quantity
    terrain: ObservationVector
    harmonic: ObservationVector
    residual: ObservationVector
    convention: _HeightConvention
    terrain_source: str | ModelSource
    harmonic_source: str | ModelSource
    row: np.ndarray | None
    column: np.ndarray | None


def _validate_convention(convention):
    if (
        not isinstance(convention, _HeightConvention)
        or not isinstance(convention.ellipsoid, Ellipsoid)
        or not isinstance(convention.reference, VerticalReference)
        or convention.reference.kind == "local"
        or convention.reference.tide is None
        or convention.latitude_kind not in ("geodetic", "geocentric")
        or convention.epoch is not None
        and (not isinstance(convention.epoch, Epoch) or convention.epoch.shape != ())
    ):
        raise ValueError("Expected explicit relief surface and height reference")
    _label(convention.frame)
    _label(convention.surface)


def _coordinates(value, count):
    raw = magnitude_in(value, u.rad)
    array = np.asarray(raw)
    if (
        np.ma.isMaskedArray(raw)
        or array.dtype.kind not in "fiu"
        or array.shape != (count,)
        or not np.isfinite(array).all()
    ):
        raise ValueError("Expected finite labelled angular coordinates")
    result = array.astype(float)
    if not np.isfinite(result).all():
        raise ValueError("Unrepresentable coordinates")
    return result


def _samples(data):
    if not isinstance(data, _PairedHeights):
        raise TypeError("Expected labelled paired height samples")
    ids = _ids(data.ids)
    lat, lon = (_coordinates(q, len(ids)) for q in (data.latitude, data.longitude))
    mask = np.asarray(data.missing)
    if (
        np.any(abs(lat) > np.pi / 2)
        or np.ma.isMaskedArray(data.missing)
        or mask.dtype != bool
        or mask.shape != (len(ids),)
    ):
        raise ValueError("Invalid latitude or explicit height mask")
    if isinstance(data.height, Quantity):
        values = data.height.to(u.m)
        if values.nominal.shape != (len(ids),):
            raise ValueError("Misaligned measured height values")
    else:
        raw = magnitude_in(data.height, u.m)
        array = np.asarray(raw)
        if (
            np.ma.isMaskedArray(raw)
            or array.dtype.kind not in "fiu"
            or array.shape != (len(ids),)
            or not np.isfinite(array[~mask]).all()
        ):
            raise ValueError("Invalid height support or unmasked nonfinite height")
        # ObservationVector carries the mask; an unavailable nominal
        # placeholder must not enter a residual.
        values = Quantity.exact(np.where(mask, 0, array).astype(float) * u.m)
    return ids, lat, lon, ObservationVector(ids, values, mask)


def _block_samples(block, convention):
    if (
        block.ellipsoid != convention.ellipsoid
        or convention.latitude_kind != "geodetic"
    ):
        raise ValueError("Harmonic relief block uses a different reference surface")
    count = len(_ids(block.ids))
    # Existing rectangular relief evaluates on the angular coordinates
    # of the ellipsoid at zero height. Check the declared match.
    geometry = geodetic_to_geocentric(
        block.geodetic_latitude, block.longitude, 0 * u.m, ellipsoid=block.ellipsoid
    )
    actual = _coordinates(block.geocentric_latitude, count)
    expected = _coordinates(geometry.latitude, count)
    if not np.allclose(actual, expected, atol=_ANGLE_ATOL, rtol=0):
        raise ValueError("Incompatible harmonic relief latitude convention")
    row, column = map(np.asarray, (block.row, block.column))
    if (
        any(np.ma.isMaskedArray(a) for a in (block.row, block.column))
        or any(
            a.dtype.kind not in "iu" or a.shape != (count,) or np.any(a < 0)
            for a in (row, column)
        )
        or len(set(zip(row, column, strict=True))) != count
    ):
        raise ValueError("Invalid harmonic block node indices")
    return _PairedHeights(
        block.ids, block.geodetic_latitude, block.longitude, block.height, block.missing
    )


def _height_comparison(
    terrain,
    harmonic,
    *,
    terrain_convention,
    harmonic_convention,
    terrain_source,
    harmonic_source,
):
    """Match common sites and subtract harmonic heights from supplied terrain.

    Parameters
    ----------
    terrain : _PairedHeights
        Labelled terrain samples, e.g. from existing nodal interpolation.
        Coordinates and heights use explicit physical units and a separate
        Boolean missing mask. Height may carry signed Quantity responses.
    harmonic : _PairedHeights or _ReliefBlock
        Labelled harmonic samples or a block from rectangular relief
        synthesis. Paired samples declare the coordinates of their
        evaluation; rectangular blocks use the geodetic zero-height
        ellipsoid before angular conversion.
    terrain_convention, harmonic_convention : _HeightConvention
        Same reference ellipsoid (including body), height type/datum/tide,
        body-fixed frame, latitude kind, explicit surface policy label
        (e.g. signed terrain or ocean surface) and scalar epoch if supplied.
        None epoch denotes a caller-declared static geometry.
    terrain_source, harmonic_source : str or ModelSource
        Nonempty source labels or original model provenance.

    Returns
    -------
    _HeightComparison
        Original terrain ID order, common coordinates in radians, both
        original labelled height columns and terrain minus harmonic
        residuals in metres. Original masks and the union residual mask
        are retained. Harmonic block row/column indices are retained where
        supplied. Missing residuals are masked placeholders, not physical
        zeros. No gravity conversion, datum shift, or centring is performed.

    Notes
    -----
    Both sides must explicitly contain every common ID, including gaps.
    Alignment is by ID, not coordinate sorting, and coordinates must also
    agree up to round-off (equivalent east meridians modulo a full turn).
    A repeated seam remains distinct labelled evaluations. For paired
    data the caller declares the actual sampling convention; no inference
    about how the supplied harmonic coefficients were evaluated is made.

    Examples
    --------
    >>> e = Ellipsoid("sphere", "Earth", 2*u.m, 0)
    >>> ref = VerticalReference("orthometric", "datum", "zero-tide")
    >>> c = _HeightConvention(e, ref, "F", "geodetic", "signed")
    >>> a = _PairedHeights(("p",), [0]*u.deg, [0]*u.deg, [2]*u.m, [False])
    >>> b = _PairedHeights(("p",), [0]*u.deg, [0]*u.deg, [50]*u.cm, [False])
    >>> r = _height_comparison(a, b, terrain_convention=c, harmonic_convention=c,
    ...                        terrain_source="terrain", harmonic_source="harmonic")
    >>> r.residual.values.nominal.magnitude.tolist()
    [1.5]
    """
    for convention in (terrain_convention, harmonic_convention):
        _validate_convention(convention)
    if terrain_convention != harmonic_convention:
        raise ValueError("Incompatible relief surface conventions")
    for source in (terrain_source, harmonic_source):
        if not isinstance(source, ModelSource):
            _label(source)
    block = harmonic if isinstance(harmonic, _ReliefBlock) else None
    if block is not None:
        harmonic = _block_samples(block, harmonic_convention)
    ids, lat, lon, observed = _samples(terrain)
    h_ids, h_lat, h_lon, predicted = _samples(harmonic)
    if set(ids) != set(h_ids):
        raise ValueError("Mismatched height sample identities")
    index = {key: i for i, key in enumerate(h_ids)}
    order = np.array([index[key] for key in ids])
    distance = abs(np.remainder(lon, 2 * np.pi) - np.remainder(h_lon[order], 2 * np.pi))
    if not np.allclose(lat, h_lat[order], rtol=0, atol=_ANGLE_ATOL) or np.any(
        np.minimum(distance, 2 * np.pi - distance) > _ANGLE_ATOL
    ):
        raise ValueError("Mismatched coordinates for common height IDs")
    predicted = predicted.take(ids, require_all=True)
    mask = tuple(a or b for a, b in zip(observed.mask, predicted.mask, strict=True))
    values = Quantity.stack(
        Quantity.exact(0 * u.m) if absent else observed.values[i] - predicted.values[i]
        for i, absent in enumerate(mask)
    )
    return _HeightComparison(
        ids,
        lat * u.rad,
        lon * u.rad,
        observed,
        predicted,
        ObservationVector(ids, values, mask),
        terrain_convention,
        terrain_source,
        harmonic_source,
        None if block is None else np.asarray(block.row)[order],
        None if block is None else np.asarray(block.column)[order],
    )


def _height_block_comparison(terrain_blocks, harmonic_blocks, **declarations):
    """Yield comparisons of corresponding common-ID blocks without a mesh.

    Block boundaries must already match; duplicate IDs across blocks
    and unequal stream lengths are refused. Validate the complete stream
    by consuming it to exhaustion.
    """
    seen = set()
    for terrain, harmonic in zip(terrain_blocks, harmonic_blocks, strict=True):
        result = _height_comparison(terrain, harmonic, **declarations)
        if seen.intersection(result.ids):
            raise ValueError("Repeated evaluation IDs across height blocks")
        seen.update(result.ids)
        yield result
