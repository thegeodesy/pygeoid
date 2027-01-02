"""Bounded partitions of already resolved rectangular grid geometry."""

from typing import NamedTuple

import numpy as np


class _GridTile(NamedTuple):
    """One complete latitude strip and its global row-major identities."""

    rows: slice
    ids: range


def _grid_tiles(request, *, max_sites):
    """Partition an existing grid request into complete latitude strips.

    Parameters
    ----------
    request : object
        Resolved rectangular geometry exposing one-dimensional `latitude`
        and `longitude` degree vectors, such as the existing GridRequest.
        Axes are read in their supplied order; the geometry owner is not
        imported or modified.
    max_sites : int
        Positive site budget for one strip, counting every grid node
        including repeated seam nodes, polar meridians and missing sites.
        Must accommodate at least one complete longitude row.

    Returns
    -------
    iterator of _GridTile
        Nonoverlapping half-open latitude row slices and corresponding
        immutable ranges of original flattened node indices. Concatenate
        the ranges to recover all row-major IDs from zero. The last strip
        may contain fewer rows. No full coordinate or identity mesh is
        allocated.

    Raises
    ------
    TypeError, ValueError
        For incompatible axes or an impossible site budget.

    Notes
    -----
    The geometry's traversal, units, seam policy and pole meridians are
    unchanged. The identity of node (i, j) is i * n_longitude + j, not a
    spatial equivalence class; coincident seam and pole locations remain
    distinct. No evaluation, coordinates, heights or masks are inferred.

    Examples
    --------
    >>> from types import SimpleNamespace
    >>> geometry = SimpleNamespace(latitude=[90, 0, -90], longitude=[0, 180, 360])
    >>> [(t.rows.start, t.rows.stop, list(t.ids))
    ...  for t in _grid_tiles(geometry, max_sites=6)]
    [(0, 2, [0, 1, 2, 3, 4, 5]), (2, 3, [6, 7, 8])]
    """
    try:
        axes = request.latitude, request.longitude
    except AttributeError as exc:
        raise TypeError("Expected resolved rectangular grid axes") from exc
    for axis in axes:
        if hasattr(axis, "units") or np.ma.isMaskedArray(axis):
            raise ValueError("Expected exact unmasked degree vectors")
        values = np.asarray(axis)
        if (
            values.ndim != 1
            or not values.size
            or values.dtype.kind not in "fiu"
            or not np.isfinite(values).all()
        ):
            raise ValueError("Expected nonempty finite real grid axes")
    latitude = np.asarray(axes[0])
    if np.any((latitude < -90) | (latitude > 90)):
        raise ValueError("Latitude outside declared degree bounds")
    ny, nx = map(len, axes)
    if type(max_sites) is not int or max_sites < nx:
        raise ValueError("Site budget must accommodate one complete longitude row")
    rows_per_strip = max_sites // nx

    def tile(first):
        stop = min(first + rows_per_strip, ny)
        return _GridTile(slice(first, stop), range(first * nx, stop * nx))

    return (tile(first) for first in range(0, ny, rows_per_strip))
