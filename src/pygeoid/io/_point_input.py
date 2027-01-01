"""Decode a bounded explicit point table without model evaluation."""

from collections.abc import Mapping, Set
from dataclasses import replace

from thegeodesy import u

from ._point_rows import _decode_point_rows
from ._point_sites import _point_sites


def _point_input(
    stream,
    *,
    roles,
    angle_unit,
    height_unit,
    delimiter,
    longitude_bounds,
    duplicate_ids,
    ellipsoid,
    frame,
    epoch,
    missing_height,
    max_rows,
    line_limit,
):
    """Return rows and sites labelled by physical source line number.

    Supply longitude bounds in degrees and a single angle unit for the
    input coordinates. The row budget includes blank lines.
    """
    if isinstance(roles, (Set, Mapping)) or isinstance(
        longitude_bounds, (Set, Mapping)
    ):
        raise ValueError("Expected ordered column roles and longitude bounds")
    roles = tuple(roles)
    if (
        len(set(roles)) != len(roles)
        or not {"latitude", "longitude"} <= set(roles)
        or set(roles) - {"id", "latitude", "longitude", "height"}
        or angle_unit not in (u.deg, u.rad)
        or height_unit not in (u.m, u.km)
        or duplicate_ids not in ("allow", "reject")
        or delimiter not in ("whitespace", ",", ";", "\t")
        or any(type(v) is not int or v <= 0 for v in (max_rows, line_limit))
    ):
        raise ValueError("Invalid column declaration or budget")
    west, east = longitude_bounds
    if not 0 < east - west <= 360:
        raise ValueError("Invalid longitude bounds in degrees")
    angle_scale = (1 * angle_unit).m_as(u.deg)
    rows = []
    seen = set()
    order = [k for k in ("id", "latitude", "longitude", "height") if k in roles]
    for number, line in enumerate(stream, 1):
        if len(line) > line_limit or number > max_rows:
            raise ValueError("Point stream budget exceeded")
        if not line.strip():
            continue
        tokens = (
            line.split()
            if delimiter == "whitespace"
            else [x.strip() for x in line.rstrip("\r\n").split(delimiter)]
        )
        if len(tokens) != len(roles) or any(
            not t or any(c.isspace() for c in t) for t in tokens
        ):
            raise ValueError(f"Wrong point field count at line {number}")
        vals = dict(zip(roles, tokens, strict=True))
        # Decode numeric syntax through the existing parser before conversion.
        try:
            (row,) = _decode_point_rows(
                [" ".join(vals[k] for k in order)],
                identifier="id" in roles,
                axis_order="lat-lon",
                height="height" in roles,
                delimiter="whitespace",
                longitude_bounds=(west / angle_scale, east / angle_scale),
                duplicate_ids="allow",
                latitude_limit=90 / angle_scale,
            )
        except ValueError as exc:
            raise ValueError(f"Invalid point field at line {number}: {exc}") from exc
        lat, lon = row.latitude * angle_scale, row.longitude * angle_scale
        if not -90 <= lat <= 90 or not west <= lon <= east:
            raise ValueError(f"Coordinate outside declared bounds at line {number}")
        if row.identifier in seen and duplicate_ids == "reject":
            raise ValueError(f"Duplicate identifier at line {number}")
        if row.identifier is not None:
            seen.add(row.identifier)
        rows.append(
            replace(
                row,
                row=number,
                latitude=lat,
                longitude=lon,
                height=None
                if row.height is None
                else (row.height * height_unit).m_as(u.m),
            )
        )
    return _point_sites(
        rows,
        ellipsoid=ellipsoid,
        frame=frame,
        epoch=epoch,
        missing_height=missing_height,
    )
