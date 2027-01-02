"""Explicit harmonic topography, separate from registered raster interpolation."""

from dataclasses import dataclass
from inspect import signature
from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid, geodetic_to_geocentric
from thegeodesy.metrology import magnitude_in
from thegeodesy.numerics import Harmonics, harmonic_size, synthesis
from thegeodesy.referencing import Epoch
from thegeodesy.referencing.heights import VerticalReference

from ._gravity import _ids
from ._harmonic_heights import (
    _harmonic_heights,
    _rectangular_harmonic_heights,
    _ReliefBlock,
)
from ._height_comparison import (
    _height_comparison,
    _HeightConvention,
    _PairedHeights,
)
from ._model import _label


class _TopographicHarmonicSamples(NamedTuple):
    model: "HarmonicTopography"
    degree: int
    ids: tuple[str, ...]
    latitude: u.Quantity
    longitude: u.Quantity
    latitude_kind: str
    geocentric_latitude: u.Quantity
    height: u.Quantity
    missing: np.ndarray

    def compare(self, terrain, *, convention, source, height_origin, coverage):
        """Compare independent terrain samples at explicitly matching support.

        Coverage declares the expected harmonic source coverage, not the
        extent of a terrain tile. Terrain and harmonic IDs and coordinates
        must match; unavailable nodes retain their respective masks.
        """
        self.model._support(height_origin, coverage)
        return _height_comparison(
            terrain,
            _PairedHeights(
                self.ids, self.latitude, self.longitude, self.height, self.missing
            ),
            terrain_convention=convention,
            harmonic_convention=self.model._convention(self.latitude_kind),
            terrain_source=source,
            harmonic_source=self.model.source_identity,
        )


class _TopographicHarmonicBlock(NamedTuple):
    model: "HarmonicTopography"
    degree: int
    block: _ReliefBlock

    def compare(self, terrain, *, convention, source, height_origin, coverage):
        """Compare a supplied terrain block, retaining the original grid indices.

        Coverage declares the expected harmonic source coverage; the
        supplied terrain need only contain the same labelled nodes.
        """
        self.model._support(height_origin, coverage)
        return _height_comparison(
            terrain,
            self.block,
            terrain_convention=convention,
            harmonic_convention=self.model._convention("geodetic"),
            terrain_source=source,
            harmonic_source=self.model.source_identity,
        )


def _angles(quantity, count=None):
    raw = magnitude_in(quantity, u.rad)
    a = np.asarray(raw)
    if (
        np.ma.isMaskedArray(raw)
        or a.dtype.kind not in "fiu"
        or a.ndim != 1
        or not a.size
        or count is not None
        and a.shape != (count,)
        or not np.isfinite(a).all()
    ):
        raise ValueError("Expected finite unmasked angular coordinates")
    a = a.astype(float)
    if not np.isfinite(a).all():
        raise ValueError("Unrepresentable angular coordinates")
    return a * u.rad


def _mask(value, shape):
    a = np.asarray(value)
    if np.ma.isMaskedArray(value) or a.dtype != bool or a.shape != shape:
        raise ValueError("Expected one explicit missing flag per site")
    return a.copy()


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class HarmonicTopography:
    """Identify complete angular height coefficients on a declared surface.

    The coefficients are numerical height magnitudes in the declared length
    unit, fully normalised real 4pi with no Condon--Shortley phase. Every
    degree from zero through the available degree is supplied; zeros are
    actual coefficients, not missing data. Coverage must explicitly be
    "global": regional coverage is not extrapolated by this object.
    Source identity, height origin, vertical reference, surface kind,
    reference ellipsoid, body-fixed frame and epoch are caller declarations.
    A None epoch explicitly denotes static topography.

    Evaluation requires an explicit degree and matching declarations.
    Height is returned in metres; the source unit is retained on the model.
    Geodetic coordinates are converted on the zero-height reference
    ellipsoid, without feeding the computed height back into the geometry.
    No gravity, radial continuation, height-origin conversion, geoid shift,
    or raster interpolation occurs here. Registered raster interpolation
    remains the separate TopographySurface.sample method.

    Examples
    --------
    >>> from thegeodesy import u
    >>> from thegeodesy.geometry import Ellipsoid
    >>> from thegeodesy.numerics import Harmonics
    >>> from thegeodesy.referencing.heights import VerticalReference
    >>> from pygeoid.models import HarmonicTopography
    >>> e = Ellipsoid("sphere", "Earth", 2*u.m, 0)
    >>> ref = VerticalReference("orthometric", "synthetic geoid", "zero-tide")
    >>> h = HarmonicTopography(
    ...     coefficients=Harmonics([250], [0]), unit=u.cm, normalisation="4pi",
    ...     ellipsoid=e, reference=ref, frame="F", epoch=None,
    ...     source_identity="synthetic", surface_kind="ice-surface",
    ...     coverage="global", height_origin="synthetic geoid")
    >>> h.evaluate([90,-90]*u.deg, [20,80]*u.deg, degree=0,
    ...     ids=("n","s"), latitude_kind="geocentric", ellipsoid=e,
    ...     reference=ref, frame="F", epoch=None, surface_kind="ice-surface",
    ...     coverage="global", height_origin="synthetic geoid",
    ...     missing=[False,False]).height.magnitude.tolist()
    [2.5, 2.5]
    """

    coefficients: Harmonics
    unit: u.Unit
    normalisation: str
    ellipsoid: Ellipsoid
    reference: VerticalReference
    frame: str
    epoch: Epoch | None
    source_identity: str
    surface_kind: str
    coverage: str
    height_origin: str

    def __post_init__(self):
        if not isinstance(self.coefficients, Harmonics):
            raise TypeError("Expected height Harmonics, not a gravity model")
        if self.normalisation != "4pi":
            raise ValueError("Require explicitly declared phase-free 4pi normalisation")
        if not isinstance(self.unit, u.Unit):
            raise TypeError("Expected a height coefficient unit")
        scale = magnitude_in(1 * self.unit, u.m)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Expected finite positive length unit scale")
        for label in (
            self.source_identity,
            self.surface_kind,
            self.frame,
            self.height_origin,
        ):
            _label(label)
        if self.coverage != "global":
            raise ValueError("Require explicit complete global coverage")
        if (
            not isinstance(self.ellipsoid, Ellipsoid)
            or not isinstance(self.reference, VerticalReference)
            or self.reference.kind == "local"
            or self.reference.tide is None
            or self.epoch is not None
            and (not isinstance(self.epoch, Epoch) or self.epoch.shape != ())
        ):
            raise ValueError("Expected explicit compatible height reference")
        if self.coefficients.degree > 3660:
            raise ValueError("Harmonic topography supports degrees through 3660")

    @property
    def available_degree(self):
        """Return the highest available complete degree, including actual zeros."""
        return self.coefficients.degree

    def _support(self, height_origin, coverage):
        if height_origin != self.height_origin or coverage != self.coverage:
            raise ValueError("Incompatible height origin or coverage")

    def _convention(self, latitude_kind):
        return _HeightConvention(
            self.ellipsoid,
            self.reference,
            self.frame,
            latitude_kind,
            self.surface_kind,
            self.epoch,
        )

    def _check(
        self,
        *,
        degree,
        latitude_kind,
        ellipsoid,
        reference,
        frame,
        epoch,
        surface_kind,
        coverage,
        height_origin,
        block_size,
    ):
        self._support(height_origin, coverage)
        if (
            ellipsoid != self.ellipsoid
            or reference != self.reference
            or frame != self.frame
            or epoch != self.epoch
            or surface_kind != self.surface_kind
            or latitude_kind not in ("geodetic", "geocentric")
            or type(block_size) is not int
            or block_size <= 0
        ):
            raise ValueError("Incompatible harmonic topography evaluation convention")
        if type(degree) is not int or not 0 <= degree <= self.available_degree:
            raise ValueError("Requested degree outside available coefficient support")
        if degree > 2190 and "extended_degree" not in signature(synthesis).parameters:
            raise NotImplementedError(
                "This foundation release does not support extended paired synthesis"
            )
        if degree == self.available_degree:
            return self.coefficients
        stop = harmonic_size(degree)
        return Harmonics(self.coefficients.cosine[:stop], self.coefficients.sine[:stop])

    def _heights(self, coefficients, phi, lam, ids, mask, block_size):
        if coefficients.degree <= 2190:
            return _harmonic_heights(
                coefficients,
                phi,
                lam,
                unit=self.unit,
                ids=ids,
                missing=mask,
                block_size=block_size,
            )
        with np.errstate(over="raise", invalid="raise"):
            values = synthesis(
                coefficients,
                phi.m_as(u.rad),
                lam.m_as(u.rad),
                extended_degree=True,
                block_size=block_size,
            ) * magnitude_in(1 * self.unit, u.m)
        return ids, np.where(mask, np.nan, values) * u.m, mask.copy()

    def evaluate(
        self,
        latitude,
        longitude,
        *,
        degree,
        ids,
        latitude_kind,
        ellipsoid,
        reference,
        frame,
        epoch,
        surface_kind,
        coverage,
        height_origin,
        missing,
        block_size=64,
    ):
        """Evaluate labelled paired sites through the explicitly requested degree."""
        coefficients = self._check(
            degree=degree,
            latitude_kind=latitude_kind,
            ellipsoid=ellipsoid,
            reference=reference,
            frame=frame,
            epoch=epoch,
            surface_kind=surface_kind,
            coverage=coverage,
            height_origin=height_origin,
            block_size=block_size,
        )
        ids = _ids(ids)
        phi, lam = _angles(latitude, len(ids)), _angles(longitude, len(ids))
        if np.any(abs(phi.magnitude) > np.pi / 2):
            raise ValueError("Latitude outside ±90 degrees")
        mask = _mask(missing, (len(ids),))
        psi = (
            geodetic_to_geocentric(phi, lam, 0 * u.m, ellipsoid=ellipsoid).latitude
            if latitude_kind == "geodetic"
            else phi
        )
        labels, values, flags = self._heights(
            coefficients, psi, lam, ids, mask, block_size
        )
        return _TopographicHarmonicSamples(
            self,
            degree,
            labels,
            phi,
            lam,
            latitude_kind,
            psi,
            values,
            flags,
        )

    def rectangular(
        self,
        latitude,
        longitude,
        *,
        degree,
        ellipsoid,
        reference,
        frame,
        epoch,
        surface_kind,
        coverage,
        height_origin,
        missing,
        block_size=64,
    ):
        """Stream geodetic rectangular nodes without constructing a full mesh."""
        coefficients = self._check(
            degree=degree,
            latitude_kind="geodetic",
            ellipsoid=ellipsoid,
            reference=reference,
            frame=frame,
            epoch=epoch,
            surface_kind=surface_kind,
            coverage=coverage,
            height_origin=height_origin,
            block_size=block_size,
        )
        lat, lon = _angles(latitude), _angles(longitude)
        if np.any(abs(lat.magnitude) > np.pi / 2):
            raise ValueError("Latitude outside ±90 degrees")
        mask = _mask(missing, (lat.size, lon.size))
        if degree <= 2190:
            for b in _rectangular_harmonic_heights(
                coefficients,
                lat,
                lon,
                unit=self.unit,
                ellipsoid=ellipsoid,
                missing=mask,
                block_size=block_size,
            ):
                yield _TopographicHarmonicBlock(self, degree, b)
            return
        for start in range(0, lat.size * lon.size, block_size):
            index = np.arange(start, min(start + block_size, lat.size * lon.size))
            row, column = np.divmod(index, lon.size)
            phi, lam = lat[row], lon[column]
            geometry = geodetic_to_geocentric(phi, lam, 0 * u.m, ellipsoid=ellipsoid)
            ids, values, flags = self._heights(
                coefficients,
                geometry.latitude,
                geometry.longitude,
                tuple(map(str, index)),
                mask[row, column],
                block_size,
            )
            block = _ReliefBlock(
                ids,
                row,
                column,
                ellipsoid,
                phi,
                geometry.latitude,
                geometry.longitude,
                values,
                flags,
            )
            yield _TopographicHarmonicBlock(self, degree, block)
