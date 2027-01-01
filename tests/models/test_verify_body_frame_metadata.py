import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch

from pygeoid.models import GravityModel
from pygeoid.models._body_coordinates import _body_coordinates
from pygeoid.models._body_field import _body_field


def _model():
    model = GravityModel(
        name="synthetic retrograde",
        body="Test",
        frame="F",
        tide_system=None,
        gm=9 * u.m**3 / u.s**2,
        radius=4 * u.m,
        coefficients=Harmonics([1, 0, 0], [0, 0, 0.5]),
    )
    kw = dict(
        ids=["equator", "near-axis", "pole"],
        latitude=[0, 89.999999, 90] * u.deg,
        longitude=[30, 60, 90] * u.deg,
        vertical=[6, 7, 8] * u.m,
        latitude_kind="planetocentric",
        longitude_direction="west",
        ellipsoid=Ellipsoid("reference", "Test", 2 * u.m, 0.1),
        frame="F",
        epoch=Epoch(2451545, scale="tt"),
        spin=-2 * u.deg / u.day,
    )
    return model, kw


def test_retrograde_near_axis_and_different_model_radius():
    model, kw = _model()
    sites, spin, mag, field = _body_field(model, block_size=2, **kw)
    assert sites.ids == tuple(kw["ids"]) and sites.frame == "F" and sites.body == "Test"
    assert spin == -2 * u.deg / u.day
    assert mag.m_as(u.rad / u.s) == pytest.approx(2 * np.pi / (180 * 86400), rel=2e-15)
    for site in sites.points.values():
        assert (
            site.position.epoch == kw["epoch"]
            and site.position.ellipsoid == kw["ellipsoid"]
        )
    phi = np.deg2rad([0, 89.999999, 90])
    lon = np.deg2rad([-30, -60, -90])
    r = np.array([6, 7, 8])
    xyz = r[:, None] * np.column_stack(
        (np.cos(phi) * np.cos(lon), np.cos(phi) * np.sin(lon), np.sin(phi))
    )
    np.testing.assert_allclose(
        sites.xyz.nominal.m_as(u.m).reshape(-1, 3), xyz, atol=2e-14, rtol=0
    )
    # Use the model expansion radius (4 m), never the ellipsoid radius (2 m).
    # The signed spin is retained as evidence; this is gravitational potential
    # only, not a rotating effective potential.
    expected = 9 / r * (1 + (4 / r) * np.sqrt(3) * np.cos(phi) * np.sin(lon) * 0.5)
    np.testing.assert_allclose(
        field.field.samples.rows.values.nominal.m_as(u.m**2 / u.s**2),
        expected,
        atol=3e-15,
        rtol=0,
    )
    # East-positive longitude does not depend on the retrograde sign.
    _, east, _, _ = _body_coordinates(model, **(kw | {"longitude_direction": "east"}))
    assert east[0].xyz.nominal.m_as(u.m)[1] > 0


def test_explicit_geodetic_and_invalid_metadata():
    model, kw = _model()
    geo = kw | dict(
        ids=["g"],
        latitude=[45] * u.deg,
        longitude=[60] * u.deg,
        vertical=[0.5] * u.m,
        latitude_kind="geodetic",
    )
    _, pts, _, _ = _body_coordinates(model, **geo)
    phi, lon = np.deg2rad([45, -60])
    e2 = 0.19
    N = 2 / np.sqrt(1 - e2 * np.sin(phi) ** 2)
    xyz = [
        (N + 0.5) * np.cos(phi) * np.cos(lon),
        (N + 0.5) * np.cos(phi) * np.sin(lon),
        (N * (1 - e2) + 0.5) * np.sin(phi),
    ]
    np.testing.assert_allclose(pts[0].xyz.nominal.m_as(u.m), xyz, atol=2e-15, rtol=0)
    for changes in (
        {"ellipsoid": Ellipsoid("reference", "Other", 2 * u.m, 0.1)},
        {"frame": "Other"},
        {"epoch": None},
        {"epoch": Epoch([2451545, 2451546], scale="tt")},
        {"longitude_direction": "implicit"},
        {"latitude_kind": "implicit"},
        {"ids": ["equator", "near-axis", ""]},
        {"latitude": [0, 1, 2] * u.dimensionless},
        {"latitude": [0, np.nan, 90] * u.deg},
        {
            "latitude": u.Quantity(
                np.ma.array([0, 1, 2], mask=[False, True, False]), u.deg
            )
        },
        {"vertical": [6, 0, 8] * u.m},
        {"spin": 1 / u.s},
        {"spin": [1, 2] * u.rad / u.s},
    ):
        with pytest.raises((TypeError, ValueError)):
            _body_coordinates(model, **(kw | changes))
    with pytest.raises(ValueError, match="physical convention"):
        _body_coordinates(object(), **kw)
