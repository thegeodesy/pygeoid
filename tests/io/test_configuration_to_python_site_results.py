"""Offline configuration, readers and public model evaluation together."""

import math

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.referencing import Epoch

from pygeoid.io._point_input import _point_input
from pygeoid.io._site_config import _read_site_config
from pygeoid.models import GlobalGravityModel

REQUEST = """
version = 1
[model]
path = "field.gfc"
max_degree = 1
[sites]
path = "sites.csv"
roles = ["longitude", "id", "latitude"]
angle_unit = "deg"
height_unit = "m"
height_mode = "constant"
height = 0
delimiter = ","
longitude_bounds = [0, 360]
duplicate_ids = "allow"
[output]
path = "out.csv"
quantities = ["potential", "inward"]
potential_unit = "m^2/s^2"
acceleration_unit = "m/s^2"
"""
MODEL = """modelname synthetic
product_type gravity_field
earth_gravity_constant 4
radius 2
max_degree 1
errors no
norm fully_normalized
tide_system zero_tide
end_of_head
gfc 0 0 1 0
gfc 1 0 0 0
gfc 1 1 0 0.1
"""


def _request(tmp_path, text=REQUEST, data="90,x,0\n270,x,0\n0,y,0\n"):
    (tmp_path / "field.gfc").write_text(MODEL)
    (tmp_path / "sites.csv").write_text(data)
    config = tmp_path / "request.toml"
    config.write_text(text)
    return _read_site_config(config)


def _evaluate(config, *, tide="zero-tide"):
    model = GlobalGravityModel.from_file(config.model, frame="F").select(
        max_degree=config.max_degree
    )
    with config.sites.open() as stream:
        rows, sites = _point_input(
            stream,
            roles=config.roles,
            angle_unit=u.Unit(config.angle_unit),
            height_unit=u.Unit(config.height_unit),
            delimiter=config.delimiter,
            longitude_bounds=config.longitude_bounds,
            duplicate_ids=config.duplicate_ids,
            ellipsoid=Ellipsoid("sphere", "Earth", 2 * u.m, 0),
            frame="F",
            epoch=Epoch(2451545, scale="tt"),
            missing_height=None
            if config.missing_height is None
            else config.missing_height * u.Unit(config.height_unit),
            max_rows=10,
            line_limit=100,
        )
    result = model.evaluate_sites(
        sites, tide_system=tide, mask=[False] * len(rows), pole_longitudes={}
    )
    return rows, result


def test_config_east_longitude_duplicate_labels_and_explicit_zero(tmp_path):
    config = _request(tmp_path)
    rows, result = _evaluate(config)
    assert [r.identifier for r in rows] == ["x", "x", "y"]
    assert [r.height for r in rows] == [None] * 3
    assert result.ids == ("1", "2", "3")
    # At r=R=2 m, GM/r=2 and P_11=√3 at equator.
    d = 0.2 * math.sqrt(3)
    actual = result.gravitational_potential.values.nominal.m_as(u.m**2 / u.s**2)
    np.testing.assert_allclose(actual, [2 + d, 2 - d, 2], atol=2e-15, rtol=0)
    east = result.total_acceleration.components[1].values.nominal.m_as(u.m / u.s**2)
    np.testing.assert_allclose(east, [0, 0, d / 2], atol=2e-15, rtol=0)
    column = REQUEST.replace('"latitude"]', '"latitude", "height"]').replace(
        'height_mode = "constant"\nheight = 0', 'height_mode = "column"'
    )
    rows2, result2 = _evaluate(
        _request(tmp_path, column, "90,x,0,0\n270,x,0,0\n0,y,0,0\n")
    )
    assert [r.height for r in rows2] == [0] * 3
    np.testing.assert_array_equal(
        result2.gravitational_potential.values.nominal.magnitude, actual
    )
    assert not config.destination.exists()


def test_configuration_and_scientific_rejections(tmp_path):
    with pytest.raises(ValueError, match="version"):
        _request(tmp_path, REQUEST.replace("version = 1", "version = 2"))
    with pytest.raises(ValueError, match="Duplicate"):
        _evaluate(_request(tmp_path, REQUEST.replace('"allow"', '"reject"')))
    with pytest.raises(ValueError, match="physical convention"):
        _evaluate(_request(tmp_path), tide="tide-free")
    with pytest.raises(ValueError):
        _evaluate(_request(tmp_path, data="361,x,0\n"))
