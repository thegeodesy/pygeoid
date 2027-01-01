from dataclasses import replace

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.fields import FieldSites
from thegeodesy.geometry import Ellipsoid, paired_sites
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch

from pygeoid.models import GlobalGravityModel


@pytest.fixture
def setup_sites():
    model = GlobalGravityModel(
        name="Control",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics([1], [0]),
    )
    epoch = Epoch(2451545, scale="tt")
    points = paired_sites(
        ["station", "station", "polar", "station"],
        [35, 35, 90, 35] * u.deg,
        [70, 70, 120, 70] * u.deg,
        [1, 1, 0, 2] * u.m,
        ellipsoid=Ellipsoid("Sphere", "Earth", 2 * u.m, 0),
        frame="F",
        epoch=epoch,
    )
    return model, FieldSites(dict(zip(("b", "a", "pole", "c"), points, strict=True)))


def components(vector):
    assert vector.frame == "NED"
    return np.column_stack(
        [c.values.nominal.m_as(u.m / u.s**2) for c in vector.components]
    )


def test_monopole_and_rotation(setup_sites):
    model, sites = setup_sites
    kw = dict(
        tide_system="zero-tide",
        mask=[False, True, False, False],
        pole_longitudes={"pole": 120 * u.deg},
        block_size=1,
    )
    out = model.evaluate_sites(sites, **kw)
    assert out.model is model and out.sites is sites
    assert out.ids == ("b", "a", "pole", "c")
    assert out.mask == (False, True, False, False)
    assert out.gravitational_potential.active.ids == ("b", "pole", "c")
    radii = np.array([3, 3, 2, 4])
    expected = 4 / radii**2
    gravity = np.column_stack((np.zeros((4, 2)), expected))
    np.testing.assert_allclose(
        out.gravitational_potential.values.nominal.m_as(u.m**2 / u.s**2),
        4 / radii,
        rtol=0,
        atol=2e-14,
    )
    np.testing.assert_allclose(
        components(out.gravitational_acceleration), gravity, rtol=0, atol=2e-14
    )
    np.testing.assert_array_equal(components(out.centrifugal_acceleration), 0)
    np.testing.assert_array_equal(
        components(out.total_acceleration), components(out.gravitational_acceleration)
    )

    spun = model.evaluate_sites(sites, omega=0.5 * u.rad / u.s, **kw)
    phi = np.deg2rad([35, 35, 90, 35])
    spin = (
        -0.25
        * radii
        * np.cos(phi)
        * np.column_stack((np.sin(phi), np.zeros(4), np.cos(phi))).T
    )
    np.testing.assert_allclose(
        components(spun.centrifugal_acceleration), spin.T, rtol=0, atol=2e-14
    )
    np.testing.assert_allclose(
        components(spun.total_acceleration), gravity + spin.T, rtol=0, atol=2e-14
    )
    for vector in (
        spun.gravitational_acceleration,
        spun.centrifugal_acceleration,
        spun.total_acceleration,
    ):
        assert vector.sites is sites
        assert all(c.ids == out.ids and c.mask == out.mask for c in vector.components)


def test_oblique_degree_one_cartesian_control(setup_sites):
    model, sites = setup_sites
    model = replace(model, coefficients=Harmonics([1, 0.03, 0.02], [0, 0, -0.04]))
    out = model.evaluate_sites(
        sites,
        tide_system="zero-tide",
        mask=[False] * 4,
        pole_longitudes={"pole": 120 * u.deg},
    )
    # Independent Cartesian derivative of V=GM/r+GM R sqrt(3) a.r/r^3.
    a = np.array([0.02, -0.04, 0.03])
    expected_v, expected_g = [], []
    for lat, lon, r in ((35, 70, 3), (35, 70, 3), (90, 120, 2), (35, 70, 4)):
        phi, lam = np.deg2rad([lat, lon])
        n = np.array(
            [-np.sin(phi) * np.cos(lam), -np.sin(phi) * np.sin(lam), np.cos(phi)]
        )
        e = np.array([-np.sin(lam), np.cos(lam), 0])
        up = np.array(
            [np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi)]
        )
        pos = r * up
        dot = a @ pos
        expected_v.append(4 / r + 8 * np.sqrt(3) * dot / r**3)
        xyz = -4 * pos / r**3 + 8 * np.sqrt(3) * (a / r**3 - 3 * dot * pos / r**5)
        expected_g.append(np.stack((n, e, -up)) @ xyz)
    np.testing.assert_allclose(
        out.gravitational_potential.values.nominal.m_as(u.m**2 / u.s**2),
        expected_v,
        rtol=0,
        atol=3e-14,
    )
    np.testing.assert_allclose(
        components(out.gravitational_acceleration), expected_g, rtol=0, atol=3e-14
    )


def test_requires_explicit_conventions(setup_sites):
    model, sites = setup_sites
    kw = dict(
        tide_system="zero-tide", mask=[False] * 4, pole_longitudes={"pole": 120 * u.deg}
    )
    for change in (
        {"tide_system": None},
        {"mask": [False]},
        {"pole_longitudes": {}},
        {"pole_longitudes": {"polar": 120 * u.deg}},
        {"omega": -0.5 * u.rad / u.s},
    ):
        with pytest.raises(ValueError):
            model.evaluate_sites(sites, **(kw | change))
    with pytest.raises(ValueError, match="convention"):
        replace(model, frame=None).evaluate_sites(sites, **kw)


def test_signed_site_and_rotation_responses(setup_sites):
    from thegeodesy.geometry import Position, Site
    from thegeodesy.metrology import Quantity

    model, original = setup_sites
    pole = original.points["pole"]
    radius = Quantity([2, 0, 0] * u.m, uncertainty=[0.1, 0, 0])
    equator = Position(radius, pole.position.ellipsoid, "F", pole.position.epoch)
    sites = FieldSites({"equator": Site("equator", equator), "polar": pole})
    omega = Quantity(0.5 * u.rad / u.s, uncertainty=0.02)
    kwargs = dict(
        tide_system="zero-tide",
        mask=[False, False],
        pole_longitudes={"polar": 30 * u.deg},
    )
    result = model.evaluate_sites(sites, omega=omega, **kwargs)
    assert result.omega.nominal.m_as(u.rad / u.s) == 0.5
    assert result.pole_longitudes["polar"].m_as(u.rad) == pytest.approx(np.pi / 6)
    g = result.gravitational_acceleration.components[2].values
    c = result.centrifugal_acceleration.components[2].values
    total = result.total_acceleration.components[2].values
    # At the equator, d(GM/r² - omega² r) = -(1 + 1/4) dr - 2 d(omega).
    unit = u.m / u.s**2
    assert g[0].uncertainty.std.m_as(unit) == pytest.approx(0.1, abs=1e-14, rel=0)
    assert total[0].uncertainty.std.m_as(unit) == pytest.approx(
        np.hypot(0.125, 0.04), abs=1e-14, rel=0
    )
    assert (total[0] - g[0] - c[0]).uncertainty.std.m_as(unit) < 1e-14
    assert total[1].uncertainty.std.m_as(unit) == 0
    with pytest.raises(ValueError, match="tide"):
        replace(model, tide_system="unspecified").evaluate_sites(
            sites, **(kwargs | dict(tide_system="unspecified"))
        )
