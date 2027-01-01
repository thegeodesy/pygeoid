import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch

from pygeoid.models import GravityModel
from pygeoid.models._body_rotation import _body_rotation

POT = u.m**2 / u.s**2
ACC = u.m / u.s**2
RATE = u.rad / u.s
EPOCH = Epoch(2451545, scale="tt")


def model(gm=4):
    return GravityModel(
        name="synthetic",
        body="Test",
        frame="F-fixed",
        tide_system=None,
        gm=gm * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics([1], [0]),
    )


def options():
    return dict(
        ids=["eq", "inclined", "pole"],
        latitude=[0, 35, 90] * u.deg,
        longitude=[30, 60, 0] * u.deg,
        vertical=[2, 3, 4] * u.m,
        latitude_kind="planetocentric",
        longitude_direction="west",
        ellipsoid=Ellipsoid("Sphere", "Test", 2 * u.m, 0),
        frame="F-fixed",
        epoch=EPOCH,
        spin=[0.1, 0.2, 0.3] * RATE,
        pole_longitudes={"pole": -45 * u.deg},
        block_size=2,
        mask=[False, True, False],
    )


def basis(phi, lam):
    return np.array(
        [
            [-np.sin(phi) * np.cos(lam), -np.sin(phi) * np.sin(lam), np.cos(phi)],
            [-np.sin(lam), np.cos(lam), 0],
            [-np.cos(phi) * np.cos(lam), -np.cos(phi) * np.sin(lam), -np.sin(phi)],
        ]
    )


def control(r, w, gm, axes):
    # Independent Cartesian projector and monopole derivative.
    c = (np.dot(w, w) * np.eye(3) - np.outer(w, w)) @ r
    g = -gm * r / np.linalg.norm(r) ** 3
    spin_p = r @ c / 2
    grav_p = gm / np.linalg.norm(r)
    total = axes @ (g + c)
    return grav_p, spin_p, axes @ g, axes @ c, total, np.linalg.norm(total), g


def values(rows, unit=POT):
    return rows.values.nominal.m_as(unit)


def test_tilted_axis_rotating_sphere_and_reversed_spin():
    kw = options()
    m = model()
    out = _body_rotation(m, **kw)
    rev = _body_rotation(m, **(kw | dict(spin=-kw["spin"])))
    alternate = _body_rotation(m, **(kw | dict(spin=kw["spin"].to(u.deg / u.day))))
    assert out.local_axes == "NED"
    assert (
        out.sites.frame == out.gravitational_samples.field.gradient.frame == "F-fixed"
    )
    assert out.sites.body == "Test"
    assert out.sites.ids == tuple(kw["ids"])
    assert (
        out.total_potential.mask
        == out.centrifugal_potential.mask
        == (False, True, False)
    )
    np.testing.assert_array_equal(out.spin.m_as(RATE), [0.1, 0.2, 0.3])
    np.testing.assert_array_equal(rev.spin.m_as(RATE), [-0.1, -0.2, -0.3])
    np.testing.assert_array_equal(
        out.sites.xyz.nominal.m_as(u.m), rev.sites.xyz.nominal.m_as(u.m)
    )
    w = np.array([0.1, 0.2, 0.3])
    phi = np.deg2rad([0, 35, 90])
    lam = np.deg2rad([-30, -60, -45])
    radii = np.array([2.0, 3.0, 4.0])
    expected_xyz = radii[:, None] * np.column_stack(
        (np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi))
    )
    expected_xyz[-1] = [0, 0, 4]
    np.testing.assert_allclose(
        out.sites.xyz.nominal.m_as(u.m).reshape(-1, 3), expected_xyz, atol=4e-15, rtol=0
    )
    for i, r in enumerate(expected_xyz):
        assert out.sites.points[kw["ids"][i]].position.epoch == EPOCH
        V, C, g, c, total, norm, gxyz = control(r, w, 4, basis(phi[i], lam[i]))
        for calculated in (out, rev):
            row = calculated.gravity[i]
            assert row.site == kw["ids"][i] and row.missing == kw["mask"][i]
            assert values(calculated.gravitational_potential)[i] == pytest.approx(
                V, abs=2e-14, rel=0
            )
            assert values(calculated.centrifugal_potential)[i] == pytest.approx(
                C, abs=2e-14, rel=0
            )
            assert values(calculated.total_potential)[i] == pytest.approx(
                V + C, abs=2e-14, rel=0
            )
            np.testing.assert_allclose(
                row.gravitational.m_as(ACC), g, atol=2e-14, rtol=0
            )
            np.testing.assert_allclose(row.centrifugal.m_as(ACC), c, atol=2e-14, rtol=0)
            np.testing.assert_allclose(row.total.m_as(ACC), total, atol=2e-14, rtol=0)
            assert row.magnitude.m_as(ACC) == pytest.approx(norm, abs=2e-14, rel=0)
            np.testing.assert_allclose(row.direction, total / norm, atol=2e-14, rtol=0)
            cartesian = np.array(
                [
                    values(x, ACC)[i]
                    for x in calculated.gravitational_samples.field.gradient.components
                ]
            )
            np.testing.assert_allclose(cartesian, gxyz, atol=2e-14, rtol=0)
    assert abs(out.gravity[-1].total.m_as(ACC)[1]) > 0.01
    assert abs(out.gravity[0].direction[0]) > 0.01  # not simply downward
    np.testing.assert_array_equal(
        values(out.total_potential), values(rev.total_potential)
    )
    np.testing.assert_array_equal(
        values(out.centrifugal_potential), values(rev.centrifugal_potential)
    )
    np.testing.assert_allclose(
        values(alternate.total_potential),
        values(out.total_potential),
        atol=2e-14,
        rtol=0,
    )


def test_oblate_geodetic_support_and_local_direction():
    phi, lam = np.deg2rad([45, 30])
    a, f, h = 2, 0.2, 0.5
    w = np.array([0.1, 0.2, 0.3])
    kw = options() | dict(
        ids=["site"],
        latitude=[45] * u.deg,
        longitude=[30] * u.deg,
        vertical=[h] * u.m,
        latitude_kind="geodetic",
        longitude_direction="east",
        ellipsoid=Ellipsoid("O", "Test", a * u.m, f),
        mask=None,
        pole_longitudes={},
    )
    result = _body_rotation(model(), **kw)
    e2 = f * (2 - f)
    N = a / np.sqrt(1 - e2 * np.sin(phi) ** 2)
    r = np.array(
        [
            (N + h) * np.cos(phi) * np.cos(lam),
            (N + h) * np.cos(phi) * np.sin(lam),
            (N * (1 - e2) + h) * np.sin(phi),
        ]
    )
    V, C, g, c, total, norm, _ = control(r, w, 4, basis(phi, lam))
    np.testing.assert_allclose(
        result.sites.xyz.nominal.m_as(u.m), r, atol=3e-15, rtol=0
    )
    assert abs(np.linalg.norm(r) - (a + h)) > 0.1
    assert abs(g[0]) > 0.1  # geodetic down axis differs from inward radial
    np.testing.assert_allclose(
        result.gravity[0].gravitational.m_as(ACC), g, atol=2e-14, rtol=0
    )
    np.testing.assert_allclose(
        result.gravity[0].centrifugal.m_as(ACC), c, atol=2e-14, rtol=0
    )
    np.testing.assert_allclose(
        result.gravity[0].direction, total / norm, atol=2e-14, rtol=0
    )
    assert values(result.total_potential)[0] == pytest.approx(V + C, abs=2e-14, rel=0)


def test_zero_spin_and_zero_magnitude_direction():
    kw = options() | dict(
        ids=["eq"],
        latitude=[0] * u.deg,
        longitude=[0] * u.deg,
        vertical=[2] * u.m,
        mask=None,
        pole_longitudes={},
    )
    zero = _body_rotation(model(), **(kw | dict(spin=[0.0, 0.0, 0.0] * RATE)))
    np.testing.assert_array_equal(values(zero.centrifugal_potential), [0])
    np.testing.assert_array_equal(values(zero.total_potential), [2])
    np.testing.assert_array_equal(zero.gravity[0].centrifugal.m_as(ACC), [0, 0, 0])
    np.testing.assert_array_equal(zero.gravity[0].direction, [0, 0, 1])
    balance = _body_rotation(model(8), **(kw | dict(spin=[0.0, 0.0, 1.0] * RATE)))
    assert balance.gravity[0].magnitude == 0 * ACC
    assert balance.gravity[0].direction is None
    np.testing.assert_array_equal(values(balance.total_potential), [6])


def test_centre_and_invalid_spin_or_coordinate_conventions():
    kw = options()
    for bad in (
        {"spin": [1, 2] * RATE},
        {"spin": 1 * RATE},
        {"spin": [1, 2, 3] / u.s},
        {"spin": u.Quantity(np.array([True, False, True], dtype=bool), RATE)},
        {"spin": [1, 2j, 3] * RATE},
        {"spin": [1, np.nan, 3] * RATE},
        {"spin": u.Quantity(np.ma.array([1, 2, 3], mask=[False, True, False]), RATE)},
        {"vertical": [0, 3, 4] * u.m},
        {"vertical": [0, 3, 4] * u.m, "mask": [True, False, False]},
        {"vertical": [-2, 0, 1] * u.m, "latitude_kind": "geodetic"},
        {"frame": "some other frame"},
        {"epoch": None},
        {"ellipsoid": Ellipsoid("S", "Other", 2 * u.m, 0)},
        {"longitude_direction": "implicit"},
        {"mask": [0, 1, 0]},
        {"mask": [True]},
    ):
        with pytest.raises((ValueError, TypeError)):
            _body_rotation(model(), **(kw | bad))
    with pytest.raises(ValueError):
        _body_rotation(model(), **(kw | dict(pole_longitudes={})))
