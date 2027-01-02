"""Offline point-command adapter checks on explicit synthetic sites."""

from dataclasses import replace
from io import StringIO

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.fields import FieldSites
from thegeodesy.gravity import GRS80, WGS84
from thegeodesy.metrology import Quantity
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch

from pygeoid.io._point_command_sites import _point_command_sites
from pygeoid.io._point_layout import PointTable
from pygeoid.io._point_rows import _PointRow
from pygeoid.io._point_sites import _point_sites
from pygeoid.io._site_config import _read_site_config
from pygeoid.models import GlobalGravityModel

CONFIG = """version = 1
[model]
path = "model.gfc"
max_degree = 1
[sites]
path = "sites.csv"
roles = ["id", "longitude", "latitude"]
angle_unit = "deg"
height_unit = "km"
height_mode = "constant"
height = 0.1
delimiter = ","
longitude_bounds = [0, 360]
duplicate_ids = "allow"
[reference]
ellipsoid = "WGS84"
frame = "F"
epoch_jd = 2451545
epoch_scale = "tt"
tide_system = "zero-tide"
[output]
path = "out.csv"
quantities = ["potential", "gradient"]
potential_unit = "m^2/s^2"
acceleration_unit = "mGal"
"""


def config(tmp_path, text=CONFIG):
    path = tmp_path / "request.toml"
    path.write_text(text)
    return _read_site_config(path)


def mixed_table(**kwargs):
    # Existing programmatically assembled table; a fallback is needed only
    # for rows with no explicit height. Repeated names are not row IDs.
    rows = (
        _PointRow(7, "001", 90, 350, None),
        _PointRow(2, "001", 0, 90, 0),
        _PointRow(10, "001", -90, 180, -20),
        _PointRow(12, "B", 90, 360, 30),
    )
    settings = dict(
        ellipsoid=WGS84.surface,
        frame="F",
        epoch=Epoch(2451545, scale="tt"),
        missing_height=100 * u.m,
    )
    return PointTable(*_point_sites(rows, **(settings | kwargs)))


def test_mixed_heights_poles_and_original_mask_order(tmp_path):
    cfg = config(tmp_path)
    table = mixed_table()
    supplied = {"10": True, "2": False, "12": False, "7": True}
    bound = _point_command_sites(table, cfg, mask=supplied)
    supplied["7"] = False
    assert bound.table is table and bound.sites is table.sites
    assert bound.sites.ids == ("7", "2", "10", "12")
    assert [r.identifier for r in bound.table.rows] == ["001", "001", "001", "B"]
    assert [r.longitude for r in bound.table.rows] == [350, 90, 180, 360]
    assert [r.height for r in bound.table.rows] == [None, 0, -20, 30]
    assert bound.effective_heights == (100, 0, -20, 30)
    assert bound.mask == (True, False, True, False)
    assert bound.tide_system == "zero-tide"
    assert tuple(bound.pole_longitudes) == ("7", "10", "12")
    assert [v.m_as(u.deg) for v in bound.pole_longitudes.values()] == [-10, -180, 0]
    a = 6378137.0
    b = a * (1 - 1 / 298.257223563)
    xyz = [[0, 0, b + 100], [0, a, 0], [0, 0, -(b - 20)], [0, 0, b + 30]]
    # Independent closed-form poles/equator. 2 nm permits ordinary
    # binary64 terrestrial-scale coordinate rounding, not height changes.
    np.testing.assert_allclose(
        bound.sites.xyz.nominal.m_as(u.m).reshape(-1, 3), xyz, atol=2e-9, rtol=0
    )
    assert (
        not cfg.model.exists()
        and not cfg.sites.exists()
        and not cfg.destination.exists()
    )


def test_pole_orientation_and_mask_survive_model_evaluation(tmp_path):
    bound = _point_command_sites(
        mixed_table(), config(tmp_path), mask=[True, False, False, False]
    )
    a = 6378137.0
    b = a * (1 - 1 / 298.257223563)
    gm, c11 = 398600441800000.0, 1e-3
    model = GlobalGravityModel(
        name="Synthetic",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=gm * u.m**3 / u.s**2,
        radius=a * u.m,
        coefficients=Harmonics([1, 0, c11], [0, 0, 0]),
    )
    actual = model.evaluate_sites(
        bound.sites,
        tide_system=bound.tide_system,
        mask=bound.mask,
        pole_longitudes=bound.pole_longitudes,
    )
    assert actual.ids == ("7", "2", "10", "12")
    assert list(actual.mask) == [True, False, False, False]
    radii = np.array([b + 100, a, b - 20, b + 30])
    # Degree-one C11 term is GM*R*sqrt(3)*C11*x/r^3.
    # All points have x=0; potential equals the monopole. At poles the
    # perturbation's gradient is +x; the explicit longitude sets N and E.
    np.testing.assert_allclose(
        actual.gravitational_potential.values.nominal.m_as(u.m**2 / u.s**2),
        gm / radii,
        rtol=0,
        atol=4e-8,
    )
    horizontal = gm * a * np.sqrt(3) * c11 / radii**3
    lam = np.deg2rad([-10, 90, -180, 0])
    # North points away from the north pole and towards it from the south.
    north = -horizontal * np.cos(lam) * np.array([1, 0, -1, 1])
    east = -horizontal * np.sin(lam)
    down = gm / radii**2
    for observed, expected in zip(
        actual.gravitational_acceleration.components, (north, east, down), strict=True
    ):
        assert list(observed.mask) == list(bound.mask)
        np.testing.assert_allclose(
            observed.values.nominal.m_as(u.m / u.s**2), expected, rtol=0, atol=3e-14
        )


def test_read_table_in_radians_keeps_physical_row_ids(tmp_path):
    text = CONFIG.replace('angle_unit = "deg"', 'angle_unit = "rad"')
    cfg = config(tmp_path, text)
    table = PointTable.from_stream(
        StringIO("001,0,0\n\n001,3.141592653589793,0\n"),
        roles=cfg.roles,
        angle_unit=u.rad,
        height_unit=u.km,
        delimiter=cfg.delimiter,
        longitude_bounds=cfg.longitude_bounds,
        duplicate_ids=cfg.duplicate_ids,
        ellipsoid=WGS84.surface,
        frame="F",
        epoch=Epoch(2451545, scale="tt"),
        missing_height=100 * u.m,
        max_rows=10,
        line_limit=100,
    )
    bound = _point_command_sites(table, cfg)
    assert bound.sites.ids == ("1", "3")
    assert bound.mask == (False, False) and not bound.pole_longitudes
    assert [r.longitude for r in bound.table.rows] == [0, 180]
    assert [r.height for r in bound.table.rows] == [None, None]
    assert bound.effective_heights == (100, 100)


@pytest.mark.parametrize(
    "change",
    [
        {"frame": "Other"},
        {"epoch": Epoch(2451546, scale="tt")},
        {"epoch": Epoch(2451545, scale="tai")},
        {"ellipsoid": GRS80.surface},
        {"missing_height": 99 * u.m},
    ],
)
def test_inconsistent_table_reference_or_effective_height(tmp_path, change):
    with pytest.raises(ValueError, match="reference|geometry"):
        _point_command_sites(mixed_table(**change), config(tmp_path))


@pytest.mark.parametrize(
    "mask",
    [
        {"001": True},
        {"7": True, "2": False},
        [1, 0, 1, 0],
        [True],
        np.ma.array([True, False, True, False], mask=[False, True, False, False]),
    ],
)
def test_invalid_mask(tmp_path, mask):
    with pytest.raises(ValueError, match="Mask|mask"):
        _point_command_sites(mixed_table(), config(tmp_path), mask=mask)


def test_config_policy_and_wrong_site_geometry(tmp_path):
    cfg = config(tmp_path)
    table = mixed_table()
    for bad in (
        replace(cfg, reference=None),
        replace(cfg, missing_height=None),
        replace(cfg, duplicate_ids="reject"),
        replace(cfg, longitude_bounds=(-180, 180)),
    ):
        with pytest.raises(ValueError):
            _point_command_sites(table, bad)
    # Table constructor checks ordered IDs but not position-row concordance.
    points = dict(table.sites.points)
    points["7"] = points["2"]
    wrong = PointTable(table.rows, FieldSites(points))
    with pytest.raises(ValueError, match="geometry"):
        _point_command_sites(wrong, cfg)


def test_column_height_policy_and_boundary_poles(tmp_path):
    text = CONFIG.replace(
        'roles = ["id", "longitude", "latitude"]',
        'roles = ["id", "longitude", "latitude", "height"]',
    )
    text = text.replace(
        'height_mode = "constant"\nheight = 0.1', 'height_mode = "column"'
    )
    text = text.replace("longitude_bounds = [0, 360]", "longitude_bounds = [-180, 180]")
    cfg = config(tmp_path, text)
    table = PointTable.from_stream(
        StringIO("a,-180,-90,0\nb,180,90,0.01\nc,0,89.999,-0.01\n"),
        roles=cfg.roles,
        angle_unit=u.deg,
        height_unit=u.km,
        delimiter=",",
        longitude_bounds=cfg.longitude_bounds,
        duplicate_ids="allow",
        ellipsoid=WGS84.surface,
        frame="F",
        epoch=Epoch(2451545, scale="tt"),
        missing_height=None,
        max_rows=10,
        line_limit=100,
    )
    result = _point_command_sites(table, cfg)
    assert result.effective_heights == (0, 10, -10)
    assert tuple(result.pole_longitudes) == ("1", "2")
    assert [v.m_as(u.deg) for v in result.pole_longitudes.values()] == [-180, -180]


def test_original_position_uncertainty_is_not_reconstructed(tmp_path):
    table = mixed_table()
    points = dict(table.sites.points)
    site = points["2"]
    measured = Quantity(site.position.xyz.nominal, uncertainty=[0.1, 0.2, 0.3])
    points["2"] = replace(site, position=replace(site.position, xyz=measured))
    existing = PointTable(table.rows, FieldSites(points))
    bound = _point_command_sites(existing, config(tmp_path))
    assert bound.table is existing and bound.sites is existing.sites
    assert (
        bound.sites.points["2"].position.xyz is existing.sites.points["2"].position.xyz
    )
    np.testing.assert_allclose(
        bound.sites.points["2"].position.xyz.uncertainty.std.m_as(u.m),
        [0.1, 0.2, 0.3],
        atol=1e-15,
        rtol=0,
    )
