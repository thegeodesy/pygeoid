"""Streaming numeric rows for the declared three-column GDF profile."""

import re
from dataclasses import dataclass
from fractions import Fraction

from ._gdf_header import read_gdf_header
from ._grid_axes import _degrees
from ._icgem import _number

_DECIMAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[EeDd][+-]?[0-9]+)?")


@dataclass(frozen=True, slots=True)
class _GDFRow:
    """One physical data row with zero-based indices on the declared axes."""

    ordinal: int
    row: int
    column: int
    longitude: float
    latitude: float
    value: float | None
    missing: bool
    tokens: tuple[str, str, str]


def _decimal(token):
    if not isinstance(token, str) or not _DECIMAL.fullmatch(token):
        raise ValueError("Expected a decimal number")
    value = _number(token)
    exact = _degrees(token.replace("D", "E").replace("d", "e"))
    return value, exact


def _marker(header, missing_token):
    declared = dict(header.declarations).get("gapvalue")
    if missing_token != declared or (
        missing_token is not None
        and (
            not isinstance(missing_token, str)
            or not missing_token
            or any(x.isspace() for x in missing_token)
        )
    ):
        raise ValueError("Missing token must match the explicit gapvalue declaration")
    if missing_token is not None and _DECIMAL.fullmatch(missing_token):
        return _decimal(missing_token)[1]
    return None


def _geometry(header, coordinate_atol):
    declarations = dict(header.declarations)
    w, e, s, n, step = (
        _decimal(declarations[k])[1]
        for k in (
            "longlimit_west",
            "longlimit_east",
            "latlimit_south",
            "latlimit_north",
            "gridstep",
        )
    )
    tol = _degrees(coordinate_atol)
    ny, nx = header.shape
    if (
        not -90 <= s <= n <= 90
        or not -180 <= w <= e <= 360
        or e - w > 360
        or not 0 <= tol < step / 2
        or abs(e - w - (nx - 1) * step) > tol
        or abs(n - s - (ny - 1) * step) > tol
    ):
        raise ValueError(
            "Exact declared geometry is incompatible with coordinate tolerance"
        )
    return w, e, s, n, step, tol


def _read_gdf_rows(
    stream,
    *,
    fields,
    missing_token,
    latitude_order,
    longitude_order,
    traversal,
    coordinate_atol,
):
    """Read a GDF header and lazily decode the declared numeric data rows.

    Parameters
    ----------
    stream : iterable of str
        Decoded physical lines, including the supported GDF header.
    fields : tuple of str
        Explicit ordered column identities. Must equal the header's
        longitude, latitude and functional names.
    missing_token : str or None
        Exact declared gapvalue token; None only when absent. A numerical
        marker also matches numerically equal decimal spellings; a text
        marker matches literally. Missing applies only to the functional.
    latitude_order, longitude_order : {'ascending', 'descending'}
        Explicit orientation of each sampled axis.
    traversal : {'latitude-major', 'longitude-major'}
        Which axis changes more slowly in the physical data rows.
    coordinate_atol : str or real
        Explicit absolute comparison tolerance in degrees, less than
        half a grid step. Zero requests exact decimal comparisons.
        No tolerance is inferred from the header's own consistency check.

    Returns
    -------
    GDFHeader, iterator of _GDFRow
        Original header, literal units and field identities, and a
        single-pass iterator of numerical rows in physical order. Row and
        column are zero-based indices on the explicitly oriented axes.
        Missing functional values have value None, not zero or NaN.

    Notes
    -----
    Validate count by exhausting the iterator, including any unexpected
    trailing physical records. Blank lines are not numeric records.
    Coordinates must lie within the literal bounds and geographic
    hemispheres before binary64 conversion; a repeated full-circle seam
    remains distinct labelled nodes. No wrapping, registration, frame,
    height, datum, time scale or functional conversion is inferred.
    The caller owns the stream and must keep it open throughout iteration.
    Exact decimal coordinate and gap-marker comparisons precede binary64
    rounding; finite numerical samples underflowing to zero are refused.

    Examples
    --------
    >>> text = '''product_type gravity_field
    ... functional geoid
    ... unit meter
    ... long_lat_unit degree
    ... latlimit_north 0
    ... latlimit_south 0
    ... longlimit_west 1
    ... longlimit_east 2
    ... gridstep 1
    ... latitude_parallels 1
    ... longitude_parallels 2
    ... number_of_gridpoints 2
    ... gapvalue 999
    ... grid_format long_lat_value
    ... longitude latitude geoid
    ... [deg.] [deg.] [meter]
    ... end_of_head
    ... 1 0 0
    ... 2 0 999.0'''
    >>> h, rows = _read_gdf_rows(text.splitlines(), fields=("longitude",
    ...     "latitude", "geoid"), missing_token="999", latitude_order="ascending",
    ...     longitude_order="ascending", traversal="latitude-major",
    ...     coordinate_atol=0)
    >>> h.unit, [(r.column, r.value, r.missing) for r in rows]
    ('meter', [(0, 0.0, False), (1, None, True)])
    """
    lines = iter(stream)
    header = read_gdf_header(lines)
    if (
        not isinstance(fields, tuple)
        or fields != header.columns
        or latitude_order not in ("ascending", "descending")
        or longitude_order not in ("ascending", "descending")
        or traversal not in ("latitude-major", "longitude-major")
    ):
        raise ValueError("Expected matching field identities and explicit grid order")
    marker = _marker(header, missing_token)
    w, e, s, n, step, tol = _geometry(header, coordinate_atol)
    ny, nx = header.shape

    def rows():
        count = 0
        previous_fast = previous_slow = None
        for ordinal, line in enumerate(lines):
            if ordinal >= ny * nx:
                raise ValueError("Unexpected trailing GDF data record")
            try:
                if (
                    not isinstance(line, str)
                    or len(line) > 65536
                    or not re.fullmatch(r"[^\r\n]*(?:\r\n?|\n)?", line)
                ):
                    raise ValueError("Expected one bounded decoded physical line")
                tokens = tuple(line.split())
                if len(tokens) != 3:
                    raise ValueError("Expected exactly three numeric fields")
                lon, x = _decimal(tokens[0])
                lat, y = _decimal(tokens[1])
                if traversal == "latitude-major":
                    row, column = divmod(ordinal, nx)
                    slow, fast = y, x
                    slow_index, fast_index = row, column
                    slow_order, fast_order = latitude_order, longitude_order
                else:
                    column, row = divmod(ordinal, ny)
                    slow, fast = x, y
                    slow_index, fast_index = column, row
                    slow_order, fast_order = longitude_order, latitude_order
                i = row if latitude_order == "ascending" else ny - 1 - row
                j = column if longitude_order == "ascending" else nx - 1 - column
                if not w <= x <= e or not s <= y <= n:
                    raise ValueError("Coordinate outside declared geographic bounds")
                if (
                    abs(x - (w + j * step)) > tol
                    or abs(y - (s + i * step)) > tol
                    or j == nx - 1
                    and abs(x - e) > tol
                    or i == ny - 1
                    and abs(y - n) > tol
                ):
                    raise ValueError("Coordinate does not match declared grid order")
                # Prevent labels which differ exactly but collapse when
                # converted to the returned binary64 coordinates.
                if fast_index:
                    if slow != previous_slow:
                        raise ValueError("Slow-axis coordinate changed within a row")
                    if not _ordered(previous_fast, fast, fast_order):
                        raise ValueError("Fast-axis order or coordinate precision")
                elif slow_index and not _ordered(previous_slow, slow, slow_order):
                    raise ValueError("Slow-axis order or coordinate precision")
                previous_fast, previous_slow = fast, slow
                token = tokens[2]
                missing = missing_token is not None and token == missing_token
                value = None
                if not missing:
                    value, exact = _decimal(token)
                    if marker is not None and exact == marker:
                        missing, value = True, None
                count += 1
                yield _GDFRow(ordinal, row, column, lon, lat, value, missing, tokens)
            except ValueError as exc:
                raise ValueError(f"GDF data row {ordinal + 1}: {exc}") from exc
        if count != ny * nx:
            raise ValueError(f"Incomplete GDF data: expected {ny * nx}, got {count}")

    return header, rows()


def _ordered(previous: Fraction, current: Fraction, order):
    if order == "ascending":
        return float(previous) < float(current)
    return float(previous) > float(current)
