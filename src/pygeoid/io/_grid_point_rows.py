"""Bridge explicit grid node declarations to ordered point tables."""

from collections.abc import Mapping
from types import MappingProxyType
from typing import NamedTuple

from thegeodesy import u

from ._grid_request import GridRequest
from ._point_layout import PointTable
from ._point_rows import _PointRow
from ._point_sites import _point_sites


class _GridPointBlock(NamedTuple):
    table: PointTable
    grid_ids: tuple[int, ...]
    physical_ids: tuple[int, ...]
    unwrapped: tuple[float, ...]
    mask: tuple[bool, ...]
    pole_longitudes: Mapping[str, u.Quantity]


def _grid_point_rows(
    request,
    height,
    *,
    ellipsoid,
    frame,
    epoch,
    block_size,
    mask=None,
):
    """Yield point tables in the declared grid's realised row-major order.

    Parameters
    ----------
    request : GridRequest
        Existing rectangular sampling declaration, including latitude
        traversal, longitude display convention and seam policy.
    height : pint.Quantity
        Explicit scalar ellipsoidal height or a height array of the
        realised latitude-by-longitude shape, in length units.
    ellipsoid : Ellipsoid
        Surface to which the supplied ellipsoidal heights refer.
    frame : str
        Position reference frame.
    epoch : Epoch
        Coordinate epoch with explicit time scale.
    block_size : int
        Maximum number of nodes in each yielded point table.
    mask : array-like of bool, optional
        Missing flags in realised grid shape. True identifies a masked
        sample; it does not remove or reindex its point row.

    Yields
    ------
    _GridPointBlock
        The existing PointTable with ordered rows in degrees and metres.
        Row numbers and corresponding evaluation IDs are one-based,
        while grid_ids are the original zero-based flat grid labels
        (also retained textually as row identifiers). physical_ids
        preserve the grid helper's repeated seam identity, without
        merging the corresponding distinct evaluation rows. unwrapped
        contains the corresponding eastward longitude magnitudes in
        degrees, separately from the displayed row longitudes. mask
        follows the point-table order. pole_longitudes maps each polar
        evaluation ID to its declared meridian in [-180, 180) degrees.

    Notes
    -----
    The existing grid helper determines realised coordinates, masks,
    heights and seam identities; the existing point helper constructs
    sites in the supplied frame and epoch. Masked points still require
    valid geometry, including finite heights. The caller must pass the
    returned mask and pole meridians to any subsequent field evaluation.
    No field, height correction, physical pole-axis equivalence or
    live-service traversal is inferred.

    Examples
    --------
    >>> from thegeodesy.geometry import Ellipsoid
    >>> from thegeodesy.referencing import Epoch
    >>> grid = GridRequest(west=0, east=360, south=90, north=90,
    ...     step=(180, 1), latitude_order="descending")
    >>> block, = _grid_point_rows(
    ...     grid, 0*u.m, ellipsoid=Ellipsoid("S", "Earth", 2*u.m, 0),
    ...     frame="F", epoch=Epoch(2451545, scale="tt"), block_size=3,
    ...     mask=[[False, True, False]])
    >>> block.table.sites.ids, block.grid_ids, block.physical_ids
    (('1', '2', '3'), (0, 1, 2), (0, 1, 0))
    >>> block.mask, tuple(float(v.m_as(u.deg))
    ...                   for v in block.pole_longitudes.values())
    ((False, True, False), (0.0, -180.0, 0.0))
    """
    if not isinstance(request, GridRequest):
        raise ValueError("Expected an explicit grid request")
    for block in request.blocks(height, block_size=block_size, mask=mask):
        ids = tuple(map(int, block["ids"]))
        rows = tuple(
            _PointRow(
                node + 1,
                str(node),
                float(lat),
                float(lon),
                float(h),
            )
            for node, lat, lon, h in zip(
                ids,
                block["latitude"].m_as(u.deg),
                block["longitude"].m_as(u.deg),
                block["height"].m_as(u.m),
                strict=True,
            )
        )
        rows, sites = _point_sites(
            rows,
            ellipsoid=ellipsoid,
            frame=frame,
            epoch=epoch,
            missing_height=None,
        )
        # A polar Cartesian position does not uniquely fix the local
        # horizontal axes. Keep the supplied meridian per evaluation ID,
        # following the point evaluation convention rather than deducing
        # it from coincident positions or from physical seam IDs.
        pole_longitudes = {
            str(row.row): ((row.longitude + 180) % 360 - 180) * u.deg
            for row in rows
            if abs(row.latitude) == 90
        }
        yield _GridPointBlock(
            PointTable(rows, sites),
            ids,
            tuple(map(int, block["physical_id"])),
            tuple(map(float, block["unwrapped"].m_as(u.deg))),
            tuple(map(bool, block["missing"])),
            MappingProxyType(pole_longitudes),
        )
