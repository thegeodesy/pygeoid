"""Reversible longitude display permutations of labelled regular rasters."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
from thegeodesy.data import ObservationVector

from ._grid_axes import _degrees, _GridAxes


def _axis(values):
    if (
        hasattr(values, "units")
        or np.ma.isMaskedArray(values)
        or np.asarray(values).dtype.kind not in "fiu"
    ):
        raise ValueError("Expected real unmasked decimal-degree axes")
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("Expected finite nonempty axes")
    return values


def _regular(axes):
    """Check the declared winding and binary64 regular axis geometry."""
    if not isinstance(axes, _GridAxes):
        raise TypeError("Expected existing grid axes")
    x, y = _axis(axes.longitude), _axis(axes.latitude)
    w, e, s, n = map(float, axes.sampled_unwrapped)
    span = _degrees(e) - _degrees(w)
    # The existing grid helper stores exact decimal index products rounded
    # individually. Reconstructing from rounded endpoints can differ a few
    # ULPs. No approximate matching is used for data or seam identities.
    eps = 8 * np.finfo(float).eps * max(360, abs(w), abs(e))
    if (
        not np.isfinite([w, e, s, n]).all()
        or not 0 <= span <= 360
        or not -90 <= s <= n <= 90
        or tuple(sorted((float(y[0]), float(y[-1])))) != (s, n)
    ):
        raise ValueError("Invalid declared grid winding or latitude bounds")
    eastward = np.linspace(w, e, x.size)
    recovered = x + 360 * np.rint((eastward - x) / 360)
    if (
        (x.size == 1 and w != e)
        or (x.size > 1 and np.any(np.diff(eastward) <= eps))
        or np.any(abs(recovered - eastward) > eps)
        or (y.size > 1 and np.any(abs(np.diff(y)) <= eps))
        or np.any(abs(y - np.linspace(y[0], y[-1], y.size)) > eps)
    ):
        raise ValueError("Irregular or unresolved declared grid axes")
    return x, y, x.size > 1 and span == 360


def _same_rows(vector, left, right):
    """Require all nominal values, masks and signed source rows to agree."""
    nominal = vector.values.nominal.magnitude
    a, b = nominal[left], nominal[right]
    return (
        np.array_equal(a, b)
        and np.array_equal(np.signbit(a), np.signbit(b))
        and np.array_equal(
            np.asarray(vector.mask)[left], np.asarray(vector.mask)[right]
        )
        and all(
            (r[left] != r[right]).nnz == 0 for r in vector.values.responses.values()
        )
    )


@dataclass(frozen=True, slots=True)
class _SeamRaster:
    """Reordered raster and both maps to its original column identities."""

    source_axes: _GridAxes
    source_ids: tuple[str, ...]
    longitude: tuple[float, ...]
    forward: tuple[int, ...]
    inverse: tuple[int, ...]
    repeated_seam: bool
    collapsed: bool
    mask: np.ndarray
    columns: Mapping

    @property
    def latitude(self):
        return tuple(self.source_axes.latitude)

    def restore(self):
        """Restore original axes, mask, source labels, values and responses.

        With a collapsed seam only exact duplicate rows are expanded. The
        original source label for the second copy is retained separately.
        """
        ny, nx = len(self.latitude), len(self.longitude)
        gather = (
            np.arange(ny)[:, None] * nx + np.asarray(self.inverse)[None, :]
        ).ravel()
        columns = {
            key: ObservationVector(
                self.source_ids,
                row.values[gather],
                tuple(np.asarray(row.mask)[gather]),
            )
            for key, row in self.columns.items()
        }
        return self.source_axes, self.mask[:, self.inverse].copy(), columns


def _grid_seam(axes, columns, *, display_bounds, mask, collapse=False):
    """Permute a labelled regular raster to a full display interval.

    Parameters
    ----------
    axes : _GridAxes
        Existing source longitude/latitude vectors and declared winding in
        degrees. Latitude row order, including pole rows, is unchanged.
    columns : mapping of str to ObservationVector
        One or more scalar channels with the same explicit row-major IDs.
        Nominal units, masks and signed uncertainty columns are retained.
    display_bounds : pair of real numbers
        West and east display boundaries in degrees, exactly 360 apart.
        Use a half-open interval, except a retained repeated seam at the west
        boundary has its second copy placed at the east boundary.
    mask : array_like of bool
        Original grid mask (True missing), shaped latitude by longitude and
        included in every channel mask.
    collapse : bool, optional
        False retains all source labels, including the repeated seam. True
        removes the second copy only of a declared full-circle source seam.
        Reject differing values (even masked payload), masks or signed source
        responses before collapse. Pole rows are never collapsed.

    Returns
    -------
    _SeamRaster
        Display longitudes in ascending order, original latitude order,
        reordered channels and mask, and reversible integer column maps.
        forward indexes the original columns in display order; inverse
        indexes display columns in the original order. A retained source
        seam away from the display cut remains two adjacent equal display
        longitudes. No extra seam is created, no interpolation or averaging.

    Examples
    --------
    >>> from thegeodesy import u
    >>> from thegeodesy.metrology import Quantity
    >>> from pygeoid.io._grid_axes import _grid_axes
    >>> a = _grid_axes(0, 360, 0, 0, 180, 1, latitude_order="ascending",
    ...     endpoint="inclusive", seam="keep", wrap="none", max_nodes=3)
    >>> v = ObservationVector(["a", "b", "c"], Quantity.exact([1, 2, 1]*u.m))
    >>> out = _grid_seam(a, {"v": v}, display_bounds=(-180, 180),
    ...     mask=[[False, False, False]], collapse=True)
    >>> out.longitude
    (-180.0, 0.0)
    >>> out.restore()[2]["v"].ids
    ('a', 'b', 'c')
    """
    x, y, repeated = _regular(axes)
    west, east = map(_degrees, display_bounds)
    if east - west != 360 or float(west) >= float(east) or type(collapse) is not bool:
        raise ValueError("Expected a full 360-degree interval and Boolean collapse")
    ny, nx = len(y), len(x)
    if (
        not isinstance(columns, Mapping)
        or not columns
        or any(
            not isinstance(k, str)
            or not k.strip()
            or not isinstance(v, ObservationVector)
            for k, v in columns.items()
        )
        or np.ma.isMaskedArray(mask)
        or np.asarray(mask).dtype != bool
        or np.shape(mask) != (ny, nx)
    ):
        raise ValueError("Expected labelled raster channels and grid mask")
    mask = np.asarray(mask)
    ids = next(iter(columns.values())).ids
    if len(ids) != nx * ny or any(
        row.ids != ids or np.any(mask.ravel() & ~np.asarray(row.mask))
        for row in columns.values()
    ):
        raise ValueError("Raster IDs, dimensions or masks disagree")
    collapse = collapse and repeated
    if collapse:
        left = np.arange(ny) * nx
        right = left + nx - 1
        if not np.array_equal(mask[:, 0], mask[:, -1]) or not all(
            _same_rows(row, left, right) for row in columns.values()
        ):
            raise ValueError("Inconsistent repeated seam samples")
    wrapped = [(_degrees(v) - west) % 360 + west for v in x]
    if repeated:
        # Both copies are one meridian by the declared full-circle winding.
        wrapped[-1] = east if wrapped[0] == west and not collapse else wrapped[0]
    count = nx - int(collapse)
    forward = tuple(sorted(range(count), key=wrapped.__getitem__))
    display = tuple(float(wrapped[j]) for j in forward)
    duplicates = sum(a == b for a, b in zip(display[:-1], display[1:], strict=True))
    expected = int(repeated and not collapse and wrapped[0] != west)
    closed = repeated and not collapse and wrapped[0] == west
    inside = display[:-1] if closed else display
    if duplicates != expected or any(
        v < float(west) or v >= float(east) for v in inside
    ):
        raise ValueError("Display precision collapses distinct meridians")
    inverse = [0] * nx
    for i, j in enumerate(forward):
        inverse[j] = i
    if collapse:
        inverse[-1] = inverse[0]
    gather = (np.arange(ny)[:, None] * nx + np.asarray(forward)[None, :]).ravel()
    display_ids = tuple(ids[i] for i in gather)
    reordered = {
        name: column.take(display_ids, require_all=not collapse)
        for name, column in columns.items()
    }
    return _SeamRaster(
        _GridAxes(axes.requested, x.copy(), y.copy(), axes.sampled_unwrapped),
        ids,
        display,
        forward,
        tuple(inverse),
        repeated,
        collapse,
        mask[:, forward].copy(),
        MappingProxyType(reordered),
    )
