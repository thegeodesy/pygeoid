"""Independent offline grid configuration controls."""

from decimal import Decimal
from io import BytesIO

import numpy as np
import pytest

from pygeoid.io._grid_command_config import (
    _grid_command_config,
    _read_grid_command_config,
)

BASE = dict(
    west=170,
    east=-170,
    south=-1,
    north=1,
    dx=10,
    dy=1,
    angle_unit="deg",
    longitude_direction="east",
    registration="node",
    latitude_order="descending",
    endpoint="require-aligned",
    seam="drop",
    wrap="minus180",
    max_nodes=9,
)


def config(**changes):
    return _grid_command_config({"version": 1, "grid": BASE | changes})


def test_crossing_and_direction():
    first = config()
    second = config(west=-170, east=170, longitude_direction="west")
    assert first.declared_bounds == (170, -170, -1, 1)
    assert second.declared_bounds == (-170, 170, -1, 1)
    assert (first.longitude_direction, second.longitude_direction) == ("east", "west")
    for parsed in (first, second):
        req = parsed.request
        assert req.requested == (170, -170, -1, 1)
        assert req.sampled_unwrapped == (170, 190, -1, 1)
        np.testing.assert_array_equal(req.longitude, [170, -180, -170])
        np.testing.assert_array_equal(req.latitude, [1, 0, -1])
        assert not req.longitude.flags.writeable
    unwrapped = config(wrap="cross-antimeridian").request
    np.testing.assert_array_equal(unwrapped.longitude, [170, 180, 190])


def test_centre_and_single_node_boundary():
    centre = config(registration="centre", south=-2, north=2, dy=2, max_nodes=4).request
    np.testing.assert_array_equal(centre.longitude, [175, -175])
    np.testing.assert_array_equal(centre.latitude, [1, -1])
    assert centre.sampled_unwrapped == (175, 185, -1, 1)
    single = config(
        west=0, east=0, south=90, north=90, wrap="none", max_nodes=1
    ).request
    np.testing.assert_array_equal(single.longitude, [0])
    np.testing.assert_array_equal(single.latitude, [90])


TOML = b"""version=1
[grid]
west=0.1
east=0.3
south=0.0
north=0.0
dx=0.1
dy=1.0
angle_unit="deg"
longitude_direction="east"
registration="node"
latitude_order="ascending"
endpoint="require-aligned"
seam="drop"
wrap="none"
max_nodes=3
"""


def test_exact_decimal_toml():
    parsed = _read_grid_command_config(BytesIO(TOML))
    assert parsed.angle_unit == "deg"
    assert parsed.declared_bounds == (
        Decimal("0.1"),
        Decimal("0.3"),
        Decimal("0.0"),
        Decimal("0.0"),
    )
    # Independent decimal endpoints; no intermediate binary64 quotient.
    np.testing.assert_array_equal(parsed.request.longitude, [0.1, 0.2, 0.3])
    np.testing.assert_array_equal(parsed.request.latitude, [0])
    with pytest.raises(ValueError):
        _read_grid_command_config(BytesIO(TOML + b"west=0.2\n"))


@pytest.mark.parametrize(
    "change",
    [
        {"angle_unit": "rad"},
        {"longitude_direction": "unknown"},
        {"registration": "pixel"},
        {"wrap": "none"},
        {"south": -91},
        {"north": -2},
        {"dx": 0},
        {"dx": 7},
        {"registration": "centre", "seam": "keep"},
        {"max_nodes": 8},
        {"max_nodes": True},
        {"west": True},
        {"west": "NaN"},
        {"west": " 170"},
        {"west": "1_70"},
        {"longitude_direction": "west", "west": 200},
        {"unknown": 1},
    ],
)
def test_invalid_extents_and_declarations(change):
    with pytest.raises(ValueError):
        config(**change)


@pytest.mark.parametrize(
    "key", ["angle_unit", "registration", "longitude_direction", "west"]
)
def test_missing_explicit_key(key):
    data = BASE.copy()
    del data[key]
    with pytest.raises(ValueError, match="Missing"):
        _grid_command_config({"version": 1, "grid": data})
    with pytest.raises(ValueError, match="version"):
        _grid_command_config({"version": True, "grid": BASE})
