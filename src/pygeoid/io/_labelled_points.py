"""Optionally labelled point inputs in bounded physical-line blocks."""

import re
from collections.abc import Mapping, Set
from dataclasses import replace

from ._point_input import _point_input
from ._point_sites import _point_sites


def _labelled_points(
    stream,
    *,
    roles,
    angle_unit,
    height_unit,
    delimiter,
    longitude_bounds,
    ellipsoid,
    frame,
    epoch,
    missing_height,
    max_rows,
    line_limit,
    block_size,
    identifier=False,
):
    """Yield point reader rows and sites with optional first-column IDs.

    Parameters
    ----------
    stream : iterable of str
        Caller-owned physical text lines; never closed by this adapter.
    roles : iterable of str
        Ordered coordinate-only roles accepted by the existing point
        reader: latitude, longitude and optional height.
    identifier : bool, optional
        True to prepend the station ID column. Default False leaves the
        coordinate layout unlabelled. IDs remain literal Unicode tokens,
        not numbers; leading zeroes are significant. Delimited field
        padding is stripped by the existing reader. Repeated IDs,
        including whitespace-padded aliases, are rejected over the
        complete input. No case folding or Unicode normalisation occurs.
    angle_unit, height_unit : pint.Unit
        Degrees or radians, and metres or kilometres, respectively.
    delimiter : str
        Whitespace, comma, semicolon or tab.
    longitude_bounds : pair of float
        Inclusive bounds in degrees, irrespective of input angle unit.
    ellipsoid : Ellipsoid
        Surface for the supplied ellipsoidal heights.
    frame : str
        Position reference frame.
    epoch : Epoch
        Coordinate epoch, including time scale.
    missing_height : pint.Quantity or None
        Explicit fallback length, or None to reject omitted heights.
    max_rows, line_limit, block_size : int
        Positive physical-line count, character count per line, and
        physical lines per block. Blank lines count towards the limits.

    Yields
    ------
    rows : tuple of _PointRow
        Ordered decoded rows with global physical line numbers, angles
        in degrees and heights in metres (or None if omitted).
    sites : FieldSites
        Sites with globally unique physical-line evaluation IDs. Station
        IDs are individual point names, distinct from evaluation IDs.

    Notes
    -----
    Blank-only blocks are skipped. The duplicate registry spans blocks
    (bounded by max_rows); the numeric reader handles all coordinate
    syntax, conversion, bounds and explicit spatial reference evidence.
    A later invalid block raises without retracting earlier yields, so
    callers requiring complete validation must exhaust the iterator before
    committing an output. No geographic correction is inferred.

    Examples
    --------
    >>> from io import StringIO
    >>> from thegeodesy import u
    >>> from thegeodesy.geometry import Ellipsoid
    >>> from thegeodesy.referencing import Epoch
    >>> source = StringIO("001 0 0\\n\\nÅ 0 1\\n")
    >>> blocks = list(_labelled_points(
    ...     source, roles=("latitude", "longitude"), identifier=True,
    ...     angle_unit=u.deg, height_unit=u.m, delimiter="whitespace",
    ...     longitude_bounds=(-180, 180),
    ...     ellipsoid=Ellipsoid("S", "Earth", 2*u.m, 0), frame="F",
    ...     epoch=Epoch(2451545, scale="tt"), missing_height=0*u.m,
    ...     max_rows=3, line_limit=100, block_size=2))
    >>> [(rows[0].identifier, sites.ids) for rows, sites in blocks]
    [('001', ('1',)), ('Å', ('3',))]
    >>> source.closed
    False
    """
    if (
        type(identifier) is not bool
        or isinstance(roles, (str, bytes, Set, Mapping))
        or any(
            type(value) is not int or value <= 0
            for value in (max_rows, line_limit, block_size)
        )
    ):
        raise ValueError("Invalid labelled point layout or budget")
    roles = tuple(roles)
    if "id" in roles:
        raise ValueError("Declare first-column ID through identifier")
    if identifier:
        roles = ("id", *roles)

    # Generators used for ordered declarations must be consumed once.
    if isinstance(longitude_bounds, (Set, Mapping)):
        raise ValueError("Expected ordered longitude bounds")
    longitude_bounds = tuple(longitude_bounds)
    spatial = dict(
        ellipsoid=ellipsoid,
        frame=frame,
        epoch=epoch,
        missing_height=missing_height,
    )
    seen = {}
    offset = 0
    batch = []
    yielded = False

    def decode(lines, offset):
        try:
            local, _ = _point_input(
                lines,
                roles=roles,
                angle_unit=angle_unit,
                height_unit=height_unit,
                delimiter=delimiter,
                longitude_bounds=longitude_bounds,
                duplicate_ids="allow",
                max_rows=len(lines),
                line_limit=line_limit,
                **spatial,
            )
        except ValueError as exc:
            # The existing reader's diagnostics use block-local line
            # numbers. Translate those to physical source line numbers.
            message = re.sub(
                r"(?<= at line )\d+",
                lambda match: str(offset + int(match.group())),
                str(exc),
            )
            raise ValueError(message) from exc
        rows = tuple(replace(row, row=row.row + offset) for row in local)
        if identifier:
            for row in rows:
                station = row.identifier
                if station in seen:
                    raise ValueError(
                        f"Duplicate identifier at line {row.row} "
                        f"(first seen at line {seen[station]})"
                    )
                seen[station] = row.row
        # Rebuild using physical line numbers, including the point names
        # used by unlabelled rows. Existing site convention remains intact.
        return _point_sites(rows, **spatial)

    for number, line in enumerate(stream, 1):
        if not isinstance(line, str):
            raise ValueError(f"Expected text point row at line {number}")
        if number > max_rows or len(line) > line_limit:
            raise ValueError(f"Point stream budget exceeded at line {number}")
        if not re.fullmatch(r"[^\r\n]*(?:\r\n?|\n)?", line):
            raise ValueError(f"Expected one physical point row at line {number}")
        batch.append(line)
        if len(batch) == block_size:
            if any(line.strip() for line in batch):
                yield decode(batch, offset)
                yielded = True
            offset += len(batch)
            batch.clear()
    if any(line.strip() for line in batch):
        yield decode(batch, offset)
        yielded = True
    if not yielded:
        raise ValueError("Expected decoded point rows")
