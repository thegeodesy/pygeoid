"""Index-preserving subsets of declared geographic rasters."""

from dataclasses import dataclass

import numpy as np
from thegeodesy import u

from ._grid_axes import _degrees
from ._grid_extent import _grid_extent


@dataclass(frozen=True, slots=True)
class _GridCrop:
    """Source-indexed raster subset, retaining separate requested bounds."""

    requested: tuple
    source_requested: tuple
    source_spacing: tuple
    latitude_order: str
    longitude_order: str
    registration: str
    endpoint: str
    seam: str
    wrap: str
    crop_wrap: str
    source_shape: tuple
    row_indices: np.ndarray
    column_indices: np.ndarray
    latitude: np.ndarray
    longitude: np.ndarray
    unwrapped_longitude: np.ndarray
    latitude_edges: np.ndarray | None
    longitude_edges: np.ndarray | None
    source_duplicate_seam: bool
    seam_columns: tuple
    values: np.ndarray | u.Quantity
    mask: np.ndarray | None


def _masked_input(value):
    if np.ma.isMaskedArray(value):
        return True
    if isinstance(value, (tuple, list)):
        return any(_masked_input(part) for part in value)
    return False


def _arc(west, east, crossing):
    if not -180 <= west <= 360 or not -180 <= east <= 360:
        raise ValueError("Invalid longitude bounds")
    if east < west and crossing:
        east += 360
    if not 0 <= east - west <= 360:
        raise ValueError("Invalid longitude arc")
    return east - west


def _grid_crop(
    raster,
    source_bounds,
    spacing,
    bounds,
    *,
    registration,
    latitude_order,
    longitude_order,
    endpoint,
    seam,
    wrap,
    crop_wrap,
    max_nodes,
    mask=None,
):
    """Crop an explicitly registered geographic raster by exact indices.

    Parameters
    ----------
    raster : array-like or pint.Quantity
        Two-dimensional values in (latitude, longitude) storage order.
        Preserve supplied units and literal values; do not infer nodata.
        Supply any missing flags explicitly via mask, not a masked array.
    source_bounds, bounds : tuple of four decimal-degree numbers
        Source and requested crop west, east, south, north. Source node
        bounds use the declared endpoint policy, crop node bounds are
        closed. For centre registration these are cell edges. Only complete
        cells inside the requested bounds are selected. Crop bounds need not
        align with source indices.
    spacing : pair of decimal-degree numbers
        Positive longitude and latitude step, respectively.
    registration, latitude_order, endpoint, seam, wrap, max_nodes
        Original grid construction settings for the existing extent helper.
        Registration is 'node' or 'centre'.
    longitude_order : {'ascending', 'descending'}
        Original column direction in unwrapped longitude.
    crop_wrap : {'none', 'cross-antimeridian'}
        Whether a decreasing crop interval may cross the antimeridian.
        Membership uses geographical longitude modulo 360 in either mode;
        a full-circle interval retains all source columns.
    mask : array-like of bool or None
        Original missing flags of the same shape; None means not supplied.

    Returns
    -------
    _GridCrop
        Values and mask copied by original row and column indices, in
        original storage order, not sorted by the crop's west bound.
        Longitude labels preserve source wrapping and separately retain
        unwrapped values. Edges, when present, are per selected cell,
        in increasing coordinate order within each cell. Distinct copies
        of a duplicated seam are both kept when selected. An empty crop
        is rejected.

    Notes
    -----
    No interpolation, unit conversion, seam deduplication, missing-value
    substitution or assessment of datum compatibility is performed.
    Membership is computed from the declared decimal endpoints and index
    products rather than rounded binary64 coordinate differences.

    Examples
    --------
    >>> r = _grid_crop([[10, 20, 30, 40, 50]], (-180, 180, 0, 0),
    ...     (90, 1), (180, 180, 0, 0), registration="node",
    ...     latitude_order="ascending", longitude_order="ascending",
    ...     endpoint="inclusive", seam="keep", wrap="minus180",
    ...     crop_wrap="none", max_nodes=10)
    >>> r.column_indices.tolist()
    [0, 4]
    >>> r.values.tolist()
    [[10, 50]]
    """
    source_bounds, spacing, bounds = map(tuple, (source_bounds, spacing, bounds))
    if len(source_bounds) != 4 or len(spacing) != 2 or len(bounds) != 4:
        raise ValueError("Expected four bounds and two grid steps")
    if longitude_order not in ("ascending", "descending") or crop_wrap not in (
        "none",
        "cross-antimeridian",
    ):
        raise ValueError("Invalid explicit crop or column order")
    # Reuse the source extent/registration contract. Its node iterator is
    # not consumed; the placeholder height is never part of the crop.
    _, axes, _ = _grid_extent(
        *source_bounds,
        *spacing,
        registration=registration,
        latitude_order=latitude_order,
        endpoint=endpoint,
        seam=seam,
        wrap=wrap,
        max_nodes=max_nodes,
        height=0 * u.m,
        block_size=1,
    )
    shape = (len(axes.latitude), len(axes.longitude))
    quantity = isinstance(raster, u.Quantity)
    raw = raster.magnitude if quantity else raster
    if (
        hasattr(raw, "units")
        or _masked_input(raw)
        or np.asarray(raw).dtype.kind not in "fiu"
        or np.shape(raw) != shape
    ):
        raise ValueError("Expected a real raster matching the declared grid")
    if mask is not None and (
        _masked_input(mask) or np.asarray(mask).dtype != bool or np.shape(mask) != shape
    ):
        raise ValueError("Expected a boolean mask matching the raster")

    west, _, south, _ = map(_degrees, source_bounds)
    dx, dy = map(_degrees, spacing)
    cw, ce, cs, cn = map(_degrees, bounds)
    span = _arc(cw, ce, crop_wrap == "cross-antimeridian")
    if not -90 <= cs <= cn <= 90:
        raise ValueError("Invalid crop latitude bounds")
    # Exact rational centres and half-widths. For node registration a
    # half-width of zero implements closed node membership.
    hx = dx / 2 if registration == "centre" else 0
    hy = dy / 2 if registration == "centre" else 0
    x = [west + hx + j * dx for j in range(shape[1])]
    y = [south + hy + i * dy for i in range(shape[0])]
    longitude = axes.longitude
    if longitude_order == "descending":
        x.reverse()
        longitude = longitude[::-1]
    if latitude_order == "descending":
        y.reverse()

    rows = np.flatnonzero([cs <= v - hy and v + hy <= cn for v in y])
    cols = np.flatnonzero([span == 360 or hx <= (v - cw) % 360 <= span - hx for v in x])
    if rows.size == 0 or cols.size == 0:
        raise ValueError("Crop contains no complete cells or nodes")
    unwrapped = np.array([float(x[j]) for j in cols])
    ledges = xedges = None
    if registration == "centre":
        ledges = np.array([(float(y[i] - hy), float(y[i] + hy)) for i in rows])
        xedges = np.array([(float(x[j] - hx), float(x[j] + hx)) for j in cols])
        if np.any(ledges[:, 0] >= ledges[:, 1]) or np.any(xedges[:, 0] >= xedges[:, 1]):
            raise ValueError("Cell edges below binary64 coordinate precision")
    duplicate = registration == "node" and (shape[1] - 1) * dx == 360
    selected_seam = (
        (0, shape[1] - 1)
        if duplicate and cols[0] == 0 and cols[-1] == shape[1] - 1
        else ()
    )
    ix = np.ix_(rows, cols)
    values = np.asarray(raw)[ix]
    absent = None if mask is None else np.asarray(mask)[ix]
    lat, lon = axes.latitude[rows], longitude[cols]
    for result in (rows, cols, lat, lon, unwrapped, ledges, xedges, values, absent):
        if result is not None:
            result.flags.writeable = False
    if quantity:
        values = values * raster.units
        values.magnitude.flags.writeable = False
    return _GridCrop(
        bounds,
        source_bounds,
        spacing,
        latitude_order,
        longitude_order,
        registration,
        endpoint,
        seam,
        wrap,
        crop_wrap,
        shape,
        rows,
        cols,
        lat,
        lon,
        unwrapped,
        ledges,
        xedges,
        duplicate,
        selected_seam,
        values,
        absent,
    )
