"""Restore independently supplied corrections on labelled geoid grids."""

from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.geometry import Ellipsoid
from thegeodesy.metrology import Quantity, magnitude_in
from thegeodesy.referencing import Epoch
from thegeodesy.referencing.heights import VerticalReference

from ._gravity import _ids
from ._topographic_samples import _sample_mask


def _axis(value, *, latitude):
    raw = magnitude_in(value, u.deg)
    if (
        np.ma.isMaskedArray(raw)
        or np.asarray(raw).dtype.kind not in "fiu"
        or np.ndim(raw) != 1
        or not np.size(raw)
        or not np.isfinite(raw).all()
    ):
        raise ValueError("Expected finite unmasked geographic node axes")
    coordinates = np.array(raw, dtype=float)
    if not np.isfinite(coordinates).all() or (
        latitude and np.any(np.abs(coordinates) > 90)
    ):
        raise ValueError("Unrepresentable or invalid geographic node axes")
    result = coordinates * u.deg
    result.magnitude.flags.writeable = False
    return result


@dataclass(frozen=True, slots=True, eq=False)
class _GeoidTerrainGrid:
    """One labelled rectilinear geoid or terrain-correction sample grid.

    Latitude and east longitude axes are geodetic angles, with IDs in
    row-major order. The vertical references describe the orthometric
    terrain height H and the ellipsoidal height h whose separation
    N = h - H is being approximated; N itself is not a terrain height.
    Values are length observations with explicit missing flags and
    labelled uncertainty responses. No datum conversion is implied.

    The stage is 'uncorrected', 'terrain-correction' or 'restored'.
    Source identifiers and the applied correction source remain distinct.
    """

    latitude: u.Quantity
    longitude: u.Quantity
    ellipsoid: Ellipsoid
    frame: str
    epoch: Epoch
    geoid_reference: VerticalReference
    ellipsoidal_reference: VerticalReference
    samples: ObservationVector
    stage: str
    source: str
    correction_source: str | None = None

    def __post_init__(self):
        lat = _axis(self.latitude, latitude=True)
        lon = _axis(self.longitude, latitude=False)
        _ids((self.frame,))
        _ids((self.source,))
        if (
            not isinstance(self.ellipsoid, Ellipsoid)
            or not isinstance(self.epoch, Epoch)
            or self.epoch.shape
            or not isinstance(self.geoid_reference, VerticalReference)
            or not isinstance(self.ellipsoidal_reference, VerticalReference)
            or self.geoid_reference.kind != "orthometric"
            or self.ellipsoidal_reference.kind != "ellipsoidal"
            or self.geoid_reference.tide is None
            or self.geoid_reference.tide != self.ellipsoidal_reference.tide
        ):
            raise ValueError("Expected explicit compatible height datum and geometry")
        if self.stage not in ("uncorrected", "terrain-correction", "restored"):
            raise ValueError("Unknown geoid restoration stage")
        if self.stage == "restored":
            _ids((self.correction_source,))
        elif self.correction_source is not None:
            raise ValueError("Unapplied grid cannot have a restoration source")
        if not isinstance(self.samples, ObservationVector) or len(
            self.samples.ids
        ) != len(lat) * len(lon):
            raise ValueError("Grid requires one labelled sample per node")
        object.__setattr__(self, "latitude", lat)
        object.__setattr__(self, "longitude", lon)
        object.__setattr__(
            self,
            "samples",
            ObservationVector(
                self.samples.ids, self.samples.values.to(u.m), self.samples.mask
            ),
        )

    @classmethod
    def from_samples(cls, column, **metadata):
        """Bind an existing (IDs, length values, missing mask) column.

        Plain nominal lengths have unknown uncertainty, not zero error.
        Nonfinite masked placeholders are replaced by zero only for the
        finite metrology storage format; the missing flags are retained.
        An explicitly supplied metrology Quantity retains its sources.
        """
        labels, values, missing = column
        ids = _ids(labels)
        mask = _sample_mask(missing, (len(ids),))
        if not isinstance(values, Quantity):
            raw = magnitude_in(values, u.m)
            if (
                np.ma.isMaskedArray(raw)
                or np.asarray(raw).dtype.kind not in "fiu"
                or np.shape(raw) != mask.shape
                or not np.isfinite(np.asarray(raw)[~mask]).all()
            ):
                raise ValueError("Invalid unmasked height correction sample")
            raw = np.asarray(raw, dtype=float)
            values = Quantity(
                np.where(mask & ~np.isfinite(raw), 0.0, raw) * u.m,
                name=metadata["source"],
            )
        # Validate the caller's original flags before any Boolean promotion.
        samples = ObservationVector(ids, values, missing)
        return cls(samples=samples, **metadata)

    @property
    def shape(self):
        return len(self.latitude), len(self.longitude)


class _GeoidRestoration(NamedTuple):
    uncorrected: _GeoidTerrainGrid
    correction: _GeoidTerrainGrid
    aligned_correction: ObservationVector
    restored: _GeoidTerrainGrid
    convention: str


def _restore_geoid_terrain(geoid, correction, *, convention):
    """Apply a supplied terrain correction once to matched geoid nodes.

    Parameters
    ----------
    geoid, correction : _GeoidTerrainGrid
        Independent labelled columns with stages 'uncorrected' and
        'terrain-correction', respectively. Both must declare the complete
        same rectangular grid, orthometric terrain datum, ellipsoid,
        ellipsoidal reference, tide, frame and scalar coordinate epoch.
        Original row/column order may differ; match exactly by node ID
        and its geodetic coordinate labels in degrees. No interpolation,
        longitude relabelling, terrain model or datum transformation.
    convention : {'subtract-topographic', 'signed-addition'}
        Subtract the nonnegative correction magnitude, as in the existing
        spherical-shell geoid approximation, or add a supplied signed
        correction. Both are length corrections, not gravity anomalies.

    Returns
    -------
    _GeoidRestoration
        Separate uncorrected, independently supplied correction, aligned
        correction and restored grids. Restored values are in the original
        geoid node order, with the union of missing flags. Masked output
        values and response rows are finite zero placeholders, never
        observations. Metrology arithmetic retains shared/unknown sources.
        A restored grid cannot receive another restoration.

    Notes
    -----
    This is an alignment and signed-addition operation, not a new geoid
    approximation. The caller is responsible for the validity of the
    supplied correction model and its actual resolution.

    Examples
    --------
    >>> options = dict(latitude=[0]*u.deg, longitude=[1, 2]*u.deg,
    ...     ellipsoid=Ellipsoid("Synthetic", "Earth", 6371*u.km, 0),
    ...     frame="F", epoch=Epoch(2451545, scale="tt"),
    ...     geoid_reference=VerticalReference("orthometric", "G", "zero-tide"),
    ...     ellipsoidal_reference=VerticalReference("ellipsoidal", "E", "zero-tide"))
    >>> g = _GeoidTerrainGrid.from_samples(
    ...     (("a", "b"), [5, 8]*u.m, [False, False]),
    ...     stage="uncorrected", source="model", **options)
    >>> c = _GeoidTerrainGrid.from_samples(
    ...     (("a", "b"), [1, 2]*u.m, [False, False]),
    ...     stage="terrain-correction", source="terrain", **options)
    >>> result = _restore_geoid_terrain(g, c, convention="subtract-topographic")
    >>> result.restored.samples.values.nominal.m_as(u.m).tolist()
    [4.0, 6.0]
    """
    if (
        not isinstance(geoid, _GeoidTerrainGrid)
        or not isinstance(correction, _GeoidTerrainGrid)
        or geoid.stage != "uncorrected"
        or correction.stage != "terrain-correction"
    ):
        raise ValueError(
            "Require an uncorrected geoid and unapplied terrain correction"
        )
    if convention not in ("subtract-topographic", "signed-addition"):
        raise ValueError("Explicit terrain correction convention required")
    if any(
        getattr(geoid, key) != getattr(correction, key)
        for key in (
            "shape",
            "ellipsoid",
            "frame",
            "epoch",
            "geoid_reference",
            "ellipsoidal_reference",
        )
    ):
        raise ValueError("Mismatched grid geometry or height datum")
    ids = geoid.samples.ids
    try:
        indices = correction.samples.positions(ids, require_all=True)
        aligned = correction.samples.take(ids, require_all=True)
    except (KeyError, ValueError) as exc:
        raise ValueError("Missing or nonmatching grid node identities") from exc
    row, col = np.divmod(np.arange(len(ids)), geoid.shape[1])
    i, j = np.divmod(indices, correction.shape[1])
    if not np.array_equal(
        geoid.latitude.magnitude[row], correction.latitude.magnitude[i]
    ) or not np.array_equal(
        geoid.longitude.magnitude[col], correction.longitude.magnitude[j]
    ):
        raise ValueError("Nonmatching coordinates for labelled grid nodes")
    missing = np.asarray(geoid.samples.mask) | np.asarray(aligned.mask)
    keep = (~missing).astype(float)
    if convention == "subtract-topographic" and np.any(
        aligned.values.nominal.magnitude[~np.asarray(aligned.mask)] < 0
    ):
        raise ValueError("Expected nonnegative topographic correction magnitude")
    with np.errstate(over="raise", invalid="raise"):
        base = geoid.samples.values * keep
        term = aligned.values * keep
        restored_values = (
            base - term if convention == "subtract-topographic" else base + term
        )
    restored = replace(
        geoid,
        samples=ObservationVector(ids, restored_values, missing),
        stage="restored",
        correction_source=correction.source,
    )
    return _GeoidRestoration(geoid, correction, aligned, restored, convention)
