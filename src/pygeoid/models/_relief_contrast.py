"""Contrast already sampled raster and harmonic relief on explicit support."""

from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.geometry import geodetic_to_geocentric

from ._gravity import _ids
from ._height_comparison import (
    _ANGLE_ATOL,
    _coordinates,
    _height_comparison,
    _HeightComparison,
    _HeightConvention,
    _PairedHeights,
    _validate_convention,
)
from ._height_expansion import HeightExpansion, _HeightSamples
from ._model import _label
from ._topography_surface import _TopographySamples


class _ReliefContrast(NamedTuple):
    comparison: _HeightComparison
    height_origin: str
    coverage: tuple[str, ...]
    terrain: _TopographySamples
    harmonic: _HeightSamples


def _check_poles(lat, lon):
    # A repeated physical pole needs distinct labelled meridians. Do
    # not identify a seam duplicate at a pole as two unique sites.
    for pole in (-np.pi / 2, np.pi / 2):
        angles = np.sort(np.remainder(lon[lat == pole], 2 * np.pi))
        if len(angles) > 1 and (
            np.any(np.diff(angles) <= _ANGLE_ATOL)
            or 2 * np.pi - angles[-1] + angles[0] <= _ANGLE_ATOL
        ):
            raise ValueError("Ambiguous pole alignment: repeated meridian")


def _relief_contrast(
    terrain,
    harmonic,
    *,
    ids,
    latitude,
    longitude,
    coverage,
    terrain_convention,
    terrain_origin,
    harmonic_origin,
):
    """Contrast two existing relief sample products without datum inference.

    Parameters
    ----------
    terrain : _TopographySamples
        Existing sampled registered topography result, with its reference,
        cells, mask and source identity.
    harmonic : _HeightSamples
        Existing HeightExpansion evaluation, including original expansion
        identity, coordinates, unit and declared reference.
    ids, latitude, longitude
        Actual ordered terrain query IDs and paired angular quantities.
        The terrain sample object does not itself retain its query labels.
    coverage : sequence of str
        Explicit common site IDs in terrain order, including missing sites.
        Both products must contain exactly these labelled sites; this
        denotes comparison coverage, not their entire source footprints.
    terrain_convention : _HeightConvention
        Independently declared terrain query ellipsoid, frame, latitude
        kind, reference, surface policy and epoch. Must agree with the
        sampled terrain reference and surface, and the harmonic expansion.
    terrain_origin, harmonic_origin : str
        Explicit height origins from the two products; must match.

    Returns
    -------
    _ReliefContrast
        Existing aligned terrain-minus-harmonic height comparison in SI
        metres, with both source identities, union mask, original sample
        objects and explicit height origin and coverage.

    Notes
    -----
    No interpolation, synthesis, datum shift or gravitational conversion
    is performed. Distinct seam labels away from poles remain valid;
    repeated labels at a pole require distinct meridians, matching by
    ID and meridian in both products. Pole and near-pole labels are not
    interchangeable. Harmonic geocentric coordinates must agree with
    the zero-height ellipsoid conversion of their declared site labels.


    Examples
    --------
    >>> from thegeodesy.geometry import Ellipsoid
    >>> from thegeodesy.numerics import Harmonics
    >>> from thegeodesy.referencing.heights import VerticalReference
    >>> from pygeoid.models._topography_surface import TopographySurface
    >>> ref = VerticalReference("orthometric", "datum", "zero-tide")
    >>> e = Ellipsoid("sphere", "Earth", 2*u.m, 0)
    >>> d = 1/60
    >>> tile = TopographySurface([0,d]*u.deg, [0,d]*u.deg,
    ...     [[0,2],[4,6]]*u.m, np.zeros((2,2), bool), "gridline", "none",
    ...     ref, "terrain", "ice-surface")
    >>> a = tile.sample([d/2]*u.deg, [d/2]*u.deg, missing=[False])
    >>> h = HeightExpansion(name="harmonic", coefficients=Harmonics([250],[0]),
    ...     unit=u.cm, normalisation="4pi", ellipsoid=e, reference=ref,
    ...     frame="F", surface="ice-surface", epoch=None)
    >>> b = h.evaluate([d/2]*u.deg, [d/2]*u.deg, ids=("p",),
    ...     latitude_kind="geodetic", ellipsoid=e, reference=ref, frame="F",
    ...     surface="ice-surface", epoch=None, missing=[False])
    >>> convention = _HeightConvention(e, ref, "F", "geodetic", "ice-surface")
    >>> result = _relief_contrast(a, b, ids=("p",), coverage=("p",),
    ...     latitude=[d/2]*u.deg, longitude=[d/2]*u.deg,
    ...     terrain_convention=convention, terrain_origin="datum",
    ...     harmonic_origin="datum")
    >>> result.comparison.residual.values.nominal.magnitude.tolist()
    [0.5]
    """
    if (
        not isinstance(terrain, _TopographySamples)
        or not isinstance(harmonic, _HeightSamples)
        or not isinstance(harmonic.expansion, HeightExpansion)
    ):
        raise TypeError("Expected existing raster and harmonic relief samples")
    _label(terrain_origin)
    _label(harmonic_origin)
    if terrain_origin != harmonic_origin:
        raise ValueError("Inconsistent relief height origin")
    _validate_convention(terrain_convention)
    if (
        terrain.reference != terrain_convention.reference
        or terrain.surface_kind != terrain_convention.surface
    ):
        raise ValueError("Inconsistent sampled terrain reference or surface")
    expansion = harmonic.expansion
    convention = _HeightConvention(
        expansion.ellipsoid,
        expansion.reference,
        expansion.frame,
        harmonic.latitude_kind,
        expansion.surface,
        expansion.epoch,
    )
    _validate_convention(convention)
    if terrain_convention != convention:
        raise ValueError("Inconsistent harmonic and terrain height reference")
    ids, coverage, h_ids = _ids(ids), _ids(coverage), _ids(harmonic.ids)
    if ids != coverage or set(ids) != set(h_ids):
        raise ValueError("Mismatched explicit common relief coverage")
    lat, lon = (_coordinates(q, len(ids)) for q in (latitude, longitude))
    hlat, hlon, psi = (
        _coordinates(q, len(h_ids))
        for q in (
            harmonic.latitude,
            harmonic.longitude,
            harmonic.geocentric_latitude,
        )
    )
    expected = (
        geodetic_to_geocentric(
            harmonic.latitude,
            harmonic.longitude,
            0 * u.m,
            ellipsoid=expansion.ellipsoid,
        ).latitude.m_as(u.rad)
        if harmonic.latitude_kind == "geodetic"
        else hlat
    )
    if not np.allclose(psi, expected, rtol=0, atol=_ANGLE_ATOL):
        raise ValueError("Incompatible harmonic geocentric coordinates")
    _check_poles(lat, lon)
    _check_poles(hlat, hlon)
    lookup = dict(zip(h_ids, hlat, strict=True))
    if any(
        (abs(p) == np.pi / 2 or abs(lookup[key]) == np.pi / 2) and p != lookup[key]
        for key, p in zip(ids, lat, strict=True)
    ):
        raise ValueError("Ambiguous pole and near-pole alignment")
    comparison = _height_comparison(
        _PairedHeights(ids, latitude, longitude, terrain.heights, terrain.missing),
        _PairedHeights(
            h_ids,
            harmonic.latitude,
            harmonic.longitude,
            harmonic.height,
            harmonic.missing,
        ),
        terrain_convention=terrain_convention,
        harmonic_convention=convention,
        terrain_source=terrain.source_identity,
        harmonic_source=expansion.name,
    )
    return _ReliefContrast(comparison, terrain_origin, coverage, terrain, harmonic)
