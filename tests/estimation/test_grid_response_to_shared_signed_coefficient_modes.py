from dataclasses import replace
from importlib import import_module

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.fields import FieldSites
from thegeodesy.geometry import Ellipsoid, paired_sites
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch

from pygeoid.estimation._grid_modes import _grid_modes
from pygeoid.models import GravityModel

P = u.m**2 / u.s**2
G = u.m / u.s**2
SOURCE_IDS = ("quadrupole", "zero", "dipole")
LAT = np.array([90.0, 0.0, -90.0])
LON = np.array([23.0, 203.0, 383.0])
HEIGHT = np.array([[0.25, 0.5, 0.25], [0.75, 1, 0.75], [1.25, 1.5, 1.25]])


def model(c, s):
    return GravityModel(
        name="synthetic",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=12 * u.m**3 / u.s**2,
        radius=3 * u.m,
        coefficients=Harmonics(c, s),
    )


def modes():
    # Intentionally different mapping and source column orders.
    return {
        "dipole": model([-0.125, 0.0625, -0.25, 0, 0, 0], [0, 0, 0.125, 0, 0, 0]),
        "quadrupole": model([0, 0, 0, 0, 0, -0.125], [0, 0, 0, 0, 0, 0.0625]),
        "zero": model(np.zeros(6), np.zeros(6)),
    }


def options(ellipsoid=None):
    mask = np.zeros(HEIGHT.shape, bool)
    mask[0, 1] = True
    return dict(
        source_ids=SOURCE_IDS,
        ellipsoid=ellipsoid or Ellipsoid("sphere", "Earth", 3 * u.m, 0),
        frame="F",
        epoch=Epoch(2451545, scale="tt"),
        tide_system="zero-tide",
        mask=mask,
        block_size=4,
    )


def gather(block_size, ellipsoid=None):
    kw = options(ellipsoid)
    kw["block_size"] = block_size
    blocks = list(_grid_modes(modes(), LAT * u.deg, LON * u.deg, HEIGHT * u.m, **kw))
    for b in blocks:
        assert b.shape == HEIGHT.shape and b.source_ids == SOURCE_IDS
        assert 0 < len(b.ids) <= block_size
        assert b.ids == tuple(map(str, b.row * len(LON) + b.column))
        assert b.ellipsoid == kw["ellipsoid"] and b.epoch == kw["epoch"]
        assert b.frame == "F" and b.tide_system == "zero-tide"
        assert b.potential.units == P and b.inward.units == b.cartesian.units == G
        np.testing.assert_array_equal(b.latitude.m_as(u.deg), LAT[b.row])
        np.testing.assert_array_equal(b.longitude.m_as(u.deg), LON[b.column])
        np.testing.assert_array_equal(b.height.m_as(u.m), HEIGHT[b.row, b.column])
        np.testing.assert_array_equal(b.missing, kw["mask"][b.row, b.column])
    assert tuple(k for b in blocks for k in b.ids) == tuple(
        map(str, range(HEIGHT.size))
    )
    return tuple(
        np.concatenate([getattr(b, name).m_as(unit) for b in blocks])
        for name, unit in (("potential", P), ("inward", G), ("cartesian", G))
    )


def analytic_spherical():
    # Real phase-free normalized degree-one and degree-two sectorial
    # gravitational potential and Cartesian gradient, independent of the
    # evaluator. The quadrupole remains present on the two-point circle.
    phi = np.repeat(np.deg2rad(LAT), len(LON))
    lam = np.tile(np.deg2rad(LON), len(LAT))
    r = 3 + HEIGHT.ravel()
    up = np.column_stack(
        (np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi))
    )
    xyz = r[:, None] * up
    x, y, z = xyz.T
    fields = modes()
    potential, inward, cartesian = [], [], []
    for key in SOURCE_IDS:
        c, s = fields[key].coefficients.cosine, fields[key].coefficients.sine
        a = np.array([c[2], s[2], c[1]])
        d = xyz @ a
        q = c[5] * (x**2 - y**2) + 2 * s[5] * x * y
        dq = np.column_stack(
            (2 * c[5] * x + 2 * s[5] * y, -2 * c[5] * y + 2 * s[5] * x, z * 0)
        )
        k1, k2 = 12 * 3 * np.sqrt(3), 12 * 9 * np.sqrt(15) / 2
        v = 12 * c[0] / r + k1 * d / r**3 + k2 * q / r**5
        g = (
            -12 * c[0] * xyz / r[:, None] ** 3
            + k1 * (a / r[:, None] ** 3 - 3 * d[:, None] * xyz / r[:, None] ** 5)
            + k2 * (dq / r[:, None] ** 5 - 5 * q[:, None] * xyz / r[:, None] ** 7)
        )
        potential.append(v)
        inward.append(-np.sum(g * up, axis=1))
        cartesian.append(g)
    return (
        np.column_stack(potential),
        np.column_stack(inward),
        np.stack(cartesian, axis=1),
    )


def test_analytic_signed_modes_zero_poles_seam_and_block_order():
    expected = analytic_spherical()
    mask = options()["mask"].ravel()
    for size in (1, 3, 4, 9):
        for result, control in zip(gather(size), expected, strict=True):
            # Small metre-scale GM/r and derivatives: 4e-14 covers
            # binary64 recurrence and pole projection roundoff.
            np.testing.assert_allclose(
                result[~mask], control[~mask], rtol=0, atol=4e-14
            )
            assert np.isnan(result[mask]).all()
            np.testing.assert_array_equal(result[~mask, 1], 0)
            # Longitude 23 and 383 describe the same location, but retain
            # distinct grid IDs and no implicit seam removal.
            np.testing.assert_allclose(
                result[[0, 3, 6]], result[[2, 5, 8]], rtol=0, atol=4e-14
            )


def test_oblate_paired_finite_differences():
    ellipsoid = Ellipsoid("oblate", "Earth", 3 * u.m, 0.1)
    kw = options(ellipsoid)
    lats, lons = np.repeat(LAT, len(LON)), np.tile(LON, len(LAT))
    hs = HEIGHT.ravel()
    ids = tuple(map(str, range(len(hs))))
    # Independent paired site API uses its own Cartesian-to-local
    # evaluation path. At poles give the canonical meridian explicitly.
    meridians = (lons + 180) % 360 - 180
    points = paired_sites(
        ids,
        lats * u.deg,
        meridians * u.deg,
        hs * u.m,
        ellipsoid=ellipsoid,
        frame="F",
        epoch=kw["epoch"],
    )
    sites = FieldSites(dict(zip(ids, points, strict=True)))
    poles = {
        key: lon * u.deg
        for key, lat, lon in zip(ids, lats, meridians, strict=True)
        if abs(lat) == 90
    }
    phi, lam = np.deg2rad(lats), np.deg2rad(meridians)
    n = np.column_stack(
        (-np.sin(phi) * np.cos(lam), -np.sin(phi) * np.sin(lam), np.cos(phi))
    )
    e = np.column_stack((-np.sin(lam), np.cos(lam), np.zeros(len(phi))))
    down = -np.column_stack(
        (np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi))
    )
    xyz = sites.xyz.nominal.m_as(u.m).reshape(-1, 3)
    rad = xyz / np.linalg.norm(xyz, axis=1)[:, None]

    def paired(m):
        out = m.evaluate_sites(
            sites,
            tide_system="zero-tide",
            mask=[False] * len(ids),
            pole_longitudes=poles,
        )
        v = out.gravitational_potential.values.nominal.m_as(P)
        g = np.column_stack(
            [
                c.values.nominal.m_as(G)
                for c in out.gravitational_acceleration.components
            ]
        )
        c = g[:, :1] * n + g[:, 1:2] * e + g[:, 2:] * down
        return v, -np.sum(c * rad, axis=1), c

    base = model([1, -0.02, 0.01, 0, 0, 0], np.zeros(6))
    eps = 1e-4
    actual = gather(4, ellipsoid)
    active = ~kw["mask"].ravel()
    for j, key in enumerate(SOURCE_IDS):
        coeff = modes()[key].coefficients

        def shifted(sign):
            c = base.coefficients.cosine + sign * eps * coeff.cosine
            s = base.coefficients.sine + sign * eps * coeff.sine
            return paired(replace(base, coefficients=Harmonics(c, s)))

        for values, plus, minus in zip(actual, shifted(1), shifted(-1), strict=True):
            # Independently evaluated paired values of order one are
            # differenced at 1e-4. Roundoff amplified by 1/eps is allowed,
            # far below the signed responses.
            np.testing.assert_allclose(
                values[active, j],
                ((plus - minus) / (2 * eps))[active],
                rtol=0,
                atol=2e-10,
            )


def test_lazy_bounded_geometry_and_invalid_conventions(monkeypatch):
    module = import_module("pygeoid.estimation._grid_modes")
    original = module.evaluate_model
    calls = []

    def checked(m, latitude, longitude, radius, **kw):
        assert len(latitude) == len(longitude) == len(radius) <= 7
        calls.append(len(radius))
        return original(m, latitude, longitude, radius, **kw)

    def reject_mesh(*args, **kwargs):
        raise AssertionError("Do not allocate a complete mesh")

    monkeypatch.setattr(module, "evaluate_model", checked)
    monkeypatch.setattr(module.np, "meshgrid", reject_mesh)
    lat = np.linspace(90, -90, 900) * u.deg
    lon = np.linspace(-180, 180, 1001) * u.deg
    kw = options() | dict(mask=np.zeros((len(lat), len(lon)), bool), block_size=7)
    stream = _grid_modes(modes(), lat, lon, 0 * u.m, **kw)
    assert calls == []
    for start in (0, 7):
        out = next(stream)
        assert out.ids == tuple(map(str, range(start, start + 7)))
    stream.close()
    assert calls == [7] * 6

    args = (modes(), LAT * u.deg, LON * u.deg, HEIGHT * u.m)
    kw = options()
    for change in (
        dict(source_ids=("zero", "zero", "dipole")),
        dict(source_ids=("zero", "dipole")),
        dict(frame="other"),
        dict(tide_system=None),
        dict(epoch="unknown"),
        dict(mask=np.zeros(HEIGHT.shape, int)),
        dict(block_size=0),
    ):
        with pytest.raises((TypeError, ValueError)):
            list(_grid_modes(*args, **(kw | change)))
    inconsistent = modes()
    inconsistent["zero"] = replace(inconsistent["zero"], radius=4 * u.m)
    with pytest.raises(ValueError, match="basis"):
        list(_grid_modes(inconsistent, *args[1:], **kw))
    incomplete = modes()
    incomplete["zero"] = None
    with pytest.raises(ValueError):
        list(_grid_modes(incomplete, *args[1:], **kw))
    with pytest.raises((ValueError, TypeError)):
        list(_grid_modes(modes(), LAT * u.m, LON * u.deg, HEIGHT * u.m, **kw))
    with pytest.raises(ValueError):
        list(_grid_modes(modes(), LAT * u.deg, LON * u.deg, [1, 2] * u.m, **kw))


def test_entirely_missing_block_preserves_axes_without_synthesis(monkeypatch):
    module = import_module("pygeoid.estimation._grid_modes")

    def reject(*args, **kwargs):
        raise AssertionError("No omitted site should be evaluated")

    monkeypatch.setattr(module, "evaluate_model", reject)
    lat = np.array([0.0]) * u.rad
    lon = np.array([0.0, 2 * np.pi]) * u.rad
    kw = options() | dict(mask=[[True, True]], block_size=1)
    blocks = list(_grid_modes(modes(), lat, lon, 0.001 * u.km, **kw))
    assert tuple(b.ids for b in blocks) == (("0",), ("1",))
    for j, b in enumerate(blocks):
        assert b.longitude.units == u.rad and b.latitude.units == u.rad
        np.testing.assert_array_equal(b.longitude.magnitude, [lon.magnitude[j]])
        np.testing.assert_array_equal(b.height.m_as(u.m), [1])
        np.testing.assert_array_equal(b.radius.m_as(u.m), [4])
        assert b.source_ids == SOURCE_IDS and b.missing.tolist() == [True]
        assert all(
            np.isnan(x.magnitude).all() for x in (b.potential, b.inward, b.cartesian)
        )
