"""Loss-aware inspection of an explicit ICGEM rectangular sample header."""

import math
import re
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class GDFHeader:
    """Declared sample extrema, shape and literal quantity metadata.

    Geometric quantities are in degrees. The bounds describe the labelled
    sample extrema, not cell edges. Registration is intentionally unknown.
    The original header, including its terminator, is retained verbatim.
    """

    lines: tuple[str, ...]
    declarations: tuple[tuple[str, str], ...]
    columns: tuple[str, ...]
    units: tuple[str, ...]
    west: float
    east: float
    south: float
    north: float
    step: float
    shape: tuple[int, int]
    functional: str
    unit: str
    registration: None = None


def read_gdf_header(stream):
    """Read a declared three-column rectangular sample header, not data.

    Parameters
    ----------
    stream : iterable of str
        Decoded physical lines, positioned at the header. Iteration stops
        immediately after the end_of_head marker.

    Returns
    -------
    GDFHeader
        Original lines and declarations in order, explicit column names
        and units, sample bounds, positive step and (latitude, longitude)
        counts. Registration is not inferred from sample extrema.

    Raises
    ------
    ValueError
        Missing, duplicate, ambiguous or inconsistent metadata, unsupported
        profile, or a coefficient rather than a rectangular sample header.

    Notes
    -----
    This deliberately supports the published long_lat_value profile with
    explicit longitude, latitude and functional column/unit rows. Other
    profiles, including height columns, require separate evidence. A
    consistent header cannot establish the data support or row order.

    Examples
    --------
    >>> text = '''product_type gravity_field
    ... functional geoid
    ... unit meter
    ... long_lat_unit degree
    ... latlimit_north 0
    ... latlimit_south 0
    ... longlimit_west 1
    ... longlimit_east 1
    ... gridstep 0.5
    ... latitude_parallels 1
    ... longitude_parallels 1
    ... number_of_gridpoints 1
    ... grid_format long_lat_value
    ... longitude latitude geoid
    ... [deg.] [deg.] [meter]
    ... end_of_head'''
    >>> info = read_gdf_header(text.splitlines(keepends=True))
    >>> info.shape, info.registration is None
    ((1, 1), True)
    """
    raw = []
    for line in stream:
        if not isinstance(line, str):
            raise ValueError("Require decoded header lines")
        if not re.fullmatch(r"[^\r\n]*(?:\r\n?|\n)?", line):
            raise ValueError("Require one physical line at a time")
        raw.append(line)
        if re.fullmatch(r"end_of_head(?:\s+=+)?", line.strip()):
            break
        if len(raw) >= 4096:
            raise ValueError("Header too long")
    else:
        raise ValueError("Missing end_of_head")
    rows = [line.strip() for line in raw[:-1] if line.strip()]
    if rows and rows[0] == "Grid File":
        rows = rows[1:]
    if len(rows) < 3:
        raise ValueError("Missing declarations and explicit columns")
    columns = tuple(rows[-2].split())
    unit_row = rows[-1]
    units = tuple(re.findall(r"\[([^\[\]]+)\]", unit_row))
    if re.sub(r"\[[^\[\]]+\]", "", unit_row).strip():
        raise ValueError("Require explicit bracketed column units")
    fields = {}
    for line in rows[:-2]:
        parts = line.split(maxsplit=1)
        if len(parts) != 2 or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", parts[0]):
            raise ValueError("Ambiguous header declaration")
        key, value = parts
        if key in {"gfc", "gfct", "trnd", "dot", "asin", "acos"}:
            raise ValueError("Unexpected coefficient record in rectangular grid header")
        if key in fields:
            raise ValueError(f"Duplicate header declaration: {key}")
        fields[key] = value

    def required(key):
        try:
            return fields[key]
        except KeyError as exc:
            raise ValueError(f"Missing header declaration: {key}") from exc

    if (
        required("product_type") != "gravity_field"
        or required("grid_format") != "long_lat_value"
        or any(
            key in fields for key in ("format", "max_degree", "earth_gravity_constant")
        )
    ):
        raise ValueError("Unsupported rectangular sample profile or coefficient header")
    functional, unit = required("functional"), required("unit")
    if (
        required("long_lat_unit") != "degree"
        or columns != ("longitude", "latitude", functional)
        or len(set(columns)) != 3
        or units != ("deg.", "deg.", unit)
    ):
        raise ValueError("Ambiguous columns or inconsistent declared units")

    def number(key):
        value = required(key)
        if not re.fullmatch(
            r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[Ee][+-]?[0-9]+)?", value
        ):
            raise ValueError(f"Invalid numeric declaration: {key}")
        x = float(value)
        if not math.isfinite(x):
            raise ValueError(f"Non-finite declaration: {key}")
        return x

    def count(key):
        value = required(key)
        if not re.fullmatch(r"[0-9]{1,12}", value) or int(value) <= 0:
            raise ValueError(f"Invalid count: {key}")
        return int(value)

    west, east, south, north, step = (
        number(key)
        for key in (
            "longlimit_west",
            "longlimit_east",
            "latlimit_south",
            "latlimit_north",
            "gridstep",
        )
    )
    nlat = count("latitude_parallels")
    nlon = count("longitude_parallels")
    if (
        not -90 <= south <= north <= 90
        or not -180 <= west <= east <= 360
        or east - west > 360
        or step <= 0
        or count("number_of_gridpoints") != nlat * nlon
    ):
        raise ValueError("Invalid sample extent, step or counts")
    for span, n in ((north - south, nlat), (east - west, nlon)):
        if (n == 1) != (span == 0):
            raise ValueError("Inconsistent singleton axis")
        # Rounded published header numbers: 1e-8 degree absolute, not a
        # registration inference or a tolerance on actual sample positions.
        if not math.isclose(
            span, step * (n - 1), rel_tol=0, abs_tol=min(1e-8, step * 1e-5)
        ):
            raise ValueError("Inconsistent sample span, step and count")
    return GDFHeader(
        tuple(raw),
        tuple(fields.items()),
        columns,
        units,
        west,
        east,
        south,
        north,
        step,
        (nlat, nlon),
        functional,
        unit,
    )
