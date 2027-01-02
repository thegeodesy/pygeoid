"""Parse explicit offline grid geometry without registering a command."""

import tomllib
from dataclasses import dataclass
from decimal import Decimal

from ._field_exchange import _DECIMAL
from ._grid_axes import _degrees
from ._grid_request import GridRequest
from ._site_config import _choice


@dataclass(frozen=True, slots=True)
class _GridCommandConfig:
    """Retain the source angular convention alongside resolved geometry."""

    angle_unit: str
    longitude_direction: str
    declared_bounds: tuple
    request: GridRequest


def _angle(value):
    if type(value) not in (int, float, str, Decimal) or not _DECIMAL.fullmatch(
        str(value)
    ):
        raise ValueError("Expected an explicit decimal angle")
    _degrees(value)  # Shared finite, representable decimal validation.
    return value


def _grid_command_config(table):
    """Resolve a version-one offline grid configuration table.

    Parameters
    ----------
    table : dict
        Exact keys ``version`` (integer 1) and ``grid``. The grid table
        must declare ``west``, ``east``, ``south``, ``north``, ``dx``, ``dy``,
        ``angle_unit`` (``deg``), ``longitude_direction`` (``east`` or
        ``west``), ``registration``, ``latitude_order``, ``endpoint``,
        ``seam``, ``wrap`` and ``max_nodes``. The last six choices follow
        GridRequest. Bounds and positive spacings may be decimal numbers
        or decimal strings. No extent, units or convention is inferred.

    Returns
    -------
    _GridCommandConfig
        Original angular declaration and a resolved GridRequest with
        immutable east-positive longitude and latitude axes in degrees.

    Notes
    -----
    West and east denote physical boundaries, not smaller and larger
    numeric longitude. A west-positive declaration is converted by exact
    sign reversal of both longitude bounds; no bounds are swapped. The
    resulting east-positive bounds must be within GridRequest's accepted
    [-180, 360] range (thus west-positive bounds lie in [-360, 180]).
    The crossing and display policy is independently declared by wrap.
    Only degrees are supported so rational endpoint counting remains
    exact; no implicit radian conversion or longitude normalisation.
    No height, field, reference frame or epoch is inferred or evaluated.

    Examples
    --------
    >>> config = _grid_command_config({"version": 1, "grid": dict(
    ...     west=170, east=-170, south=-1, north=1, dx=10, dy=1,
    ...     angle_unit="deg", longitude_direction="east", registration="node",
    ...     latitude_order="descending", endpoint="require-aligned",
    ...     seam="drop", wrap="minus180", max_nodes=9)})
    >>> config.request.longitude.tolist(), config.request.latitude.tolist()
    ([170.0, -180.0, -170.0], [1.0, 0.0, -1.0])
    """
    if (
        not isinstance(table, dict)
        or set(table) != {"version", "grid"}
        or type(table["version"]) is not int
        or table["version"] != 1
    ):
        raise ValueError("Invalid grid configuration version or tables")
    data = table["grid"]
    angles = ("west", "east", "south", "north", "dx", "dy")
    options = (
        "registration",
        "latitude_order",
        "endpoint",
        "seam",
        "wrap",
        "max_nodes",
    )
    if not isinstance(data, dict) or set(data) != {
        *angles,
        *options,
        "angle_unit",
        "longitude_direction",
    }:
        raise ValueError("Missing or unknown grid configuration keys")
    unit = _choice(data["angle_unit"], ("deg",))
    direction = _choice(data["longitude_direction"], ("east", "west"))
    west, east, south, north, dx, dy = (_angle(data[key]) for key in angles)
    declared = (west, east, south, north)
    if direction == "west":
        # Decimal.copy_negate is exact independent of the decimal context.
        west, east = (Decimal(str(x)).copy_negate() for x in (west, east))
    request = GridRequest(
        west=west,
        east=east,
        south=south,
        north=north,
        step=(dx, dy),
        version=table["version"],
        **{key: data[key] for key in options},
    )
    return _GridCommandConfig(unit, direction, declared, request)


def _read_grid_command_config(stream):
    """Parse a version-one TOML binary stream using exact decimal angles.

    Only the supplied stream is read. Duplicate TOML keys and unrecognised
    fields are rejected; no paths or model files are interpreted.
    """
    return _grid_command_config(tomllib.load(stream, parse_float=Decimal))
