"""Registered, caller-supplied ice-surface tiles on a declared geoid."""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in
from thegeodesy.referencing.heights import VerticalReference

from ._topographic_samples import _topographic_samples


class _TopographySamples(NamedTuple):
    heights: u.Quantity
    missing: np.ndarray
    cells: np.ndarray
    reference: VerticalReference
    source_identity: str
    surface_kind: str


def _array(value, unit):
    a = magnitude_in(value, unit)
    if np.ma.is_masked(a) or np.asarray(a).dtype.kind not in "fiu":
        raise ValueError("Expected real values and explicit missing flags")
    return np.array(a, dtype=float, copy=True)


def _mask(value, shape):
    a = np.asarray(value)
    if np.ma.is_masked(value) or a.dtype != bool or a.shape != shape:
        raise ValueError("Expected explicit aligned missing flags")
    return a.copy()


@dataclass(frozen=True, slots=True)
class TopographySurface:
    """One supplied one-arcminute Ice Surface tile, independent of gravity.

    Parameters
    ----------
    latitude, longitude : pint.Quantity
        Registered sample axes in their original stored order (degrees
        or equivalent). For a pixel raster these are the cell centres.
        Longitude is east-positive and unwrapped within the crop.
    heights : pint.Quantity
        Signed ice-surface heights H above the declared geoid, in metres
        or equivalent, with latitude-by-longitude shape.
    missing : array_like of bool
        True for unavailable sample nodes. Missing heights are never filled.
    registration : {'gridline', 'pixel'}
        Original raster registration. Pixel bounds are cell edges, but
        interpolation is restricted to the centres.
    seam : {'none', 'duplicate'}
        Duplicate is a full-circle gridline seam with equal copies.
    reference : VerticalReference
        Explicit orthometric vertical datum and tide declaration. An unknown
        tide remains unknown; this object does not convert vertical datums.
    source_identity : str
        Identity of the supplied tile (e.g. the verified source digest).
    surface_kind : str
        Explicit "ice-surface" declaration; not interchangeable with bedrock.

    Notes
    -----
    This object holds only the caller's supplied tile, copied in original
    storage order. It does not infer a geoid, synthesize gravity, fetch
    data, convert to ellipsoidal height or extrapolate masked/outside cells.
    """

    latitude: u.Quantity
    longitude: u.Quantity
    heights: u.Quantity
    missing: np.ndarray
    registration: str
    seam: str
    reference: VerticalReference
    source_identity: str
    surface_kind: str

    def __post_init__(self):
        if (
            self.surface_kind != "ice-surface"
            or self.registration not in ("gridline", "pixel")
            or self.seam not in ("none", "duplicate")
            or (self.registration == "pixel" and self.seam == "duplicate")
            or not isinstance(self.reference, VerticalReference)
            or self.reference.kind != "orthometric"
            or not isinstance(self.source_identity, str)
            or not self.source_identity.strip()
        ):
            raise ValueError("Explicit registered ice surface and geoid datum required")
        y = _array(self.latitude, u.deg)
        x = _array(self.longitude, u.deg)
        h = _array(self.heights, u.m)
        m = _mask(self.missing, h.shape)
        if any(
            a.ndim != 1
            or len(a) < 2
            or not np.allclose(abs(np.diff(a)), 1 / 60, atol=1e-12, rtol=0)
            for a in (y, x)
        ):
            raise ValueError("Expected one-arcminute sample axes")
        if self.registration == "pixel" and np.any(abs(y) > 90 - 1 / 120 + 1e-12):
            raise ValueError("Pixel edges beyond pole")
        # Validate all tile support once, including pole and seam consistency,
        # using the same nodal interpolation rules as actual requests.
        empty = np.empty(0) * u.deg
        _topographic_samples(
            y * u.deg,
            x * u.deg,
            h * u.m,
            empty,
            empty,
            registration="node",
            periodic=self.seam == "duplicate",
            missing=m,
        )
        for name, a, unit in (
            ("latitude", y, u.deg),
            ("longitude", x, u.deg),
            ("heights", h, u.m),
        ):
            q = u.Quantity(a, unit)
            q.magnitude.flags.writeable = False
            object.__setattr__(self, name, q)
        m.flags.writeable = False
        object.__setattr__(self, "missing", m)

    def sample(self, latitude, longitude, *, missing):
        """Interpolate paired coordinates, retaining physical cell ownership.

        Parameters
        ----------
        latitude, longitude : pint.Quantity
            Paired coordinates of the same shape, in angular units. Use
            unwrapped longitude on regional crops. A duplicate full seam
            wraps to its canonical interval.
        missing : array_like of bool
            Explicit omitted queries, same shape as the coordinates.

        Returns
        -------
        _TopographySamples
            Signed metres above the declared geoid with NaN for missing.
            The cells array has trailing (row, column) indices of the 2x2
            bracketing cell in original tile order. An outside or explicitly
            omitted query has (-1, -1); inside nodata retains its cell.
            Source, surface kind and vertical reference are unchanged.

        Examples
        --------
        >>> d = 1/60
        >>> tile = TopographySurface(
        ...     [0,d]*u.deg, [0,d]*u.deg, [[0,2],[4,6]]*u.m,
        ...     np.zeros((2,2), bool), "gridline", "none",
        ...     VerticalReference("orthometric","synthetic geoid",None),
        ...     "synthetic tile", "ice-surface")
        >>> result = tile.sample([d/2]*u.deg, [d/2]*u.deg, missing=[False])
        >>> result.heights.magnitude.tolist(), result.cells.tolist()
        ([3.0], [[0, 0]])
        """
        py, px = _array(latitude, u.deg), _array(longitude, u.deg)
        absent = _mask(missing, py.shape)
        h, mask = _topographic_samples(
            self.latitude,
            self.longitude,
            self.heights,
            py * u.deg,
            px * u.deg,
            registration="node",
            periodic=self.seam == "duplicate",
            missing=self.missing,
        )
        # Match the existing sampler's ascending search-right ownership
        # convention, then translate back to original row/column indices.
        y, x = self.latitude.magnitude, self.longitude.magnitude
        ys = y[::-1] if y[0] > y[-1] else y
        xs = x[::-1] if x[0] > x[-1] else x
        if self.seam == "duplicate":
            px = (px - xs[0]) % 360 + xs[0]
        outside = (py < ys[0]) | (py > ys[-1]) | (px < xs[0]) | (px > xs[-1])
        cells = []
        for axis, ordered, query in ((y, ys, py), (x, xs, px)):
            i = np.clip(
                np.searchsorted(ordered, query, side="right") - 1, 0, len(axis) - 2
            )
            if axis[0] > axis[-1]:
                i = len(axis) - 2 - i
            cells.append(np.where(absent | outside, -1, i))
        mask = mask | absent
        return _TopographySamples(
            np.where(mask, np.nan, h.m_as(u.m)) * u.m,
            mask,
            np.stack(cells, axis=-1),
            self.reference,
            self.source_identity,
            self.surface_kind,
        )

    def sample_block(self, block):
        """Retain the supplied grid-node block and independently sampled H."""
        return block, self.sample(
            block["latitude"], block["unwrapped"], missing=block["missing"]
        )
