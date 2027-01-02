"""Physical parity controls for labelled sites and rectangular geodetic grids."""

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.fields import FieldSites
from thegeodesy.geometry import Ellipsoid, paired_sites
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch

from pygeoid.models import GlobalGravityModel

# Small synthetic metre-scale model; fixed absolute tolerances allow roundoff
# from geodetic conversion without hiding component/sign/normalization errors.
ATOL = 1e-13
GM = 4.0
R = 2.0
A = 2.5
F = 0.2
DIPOLE = np.array([0.03, -0.04, 0.02])  # C11, S11, C10


def _basis(latitude, longitude):
    """Rows of the NED-to-body-fixed Cartesian transformation's transpose."""
    phi, lam = np.deg2rad(latitude), np.deg2rad(longitude)
    cp, sp = np.cos(phi), np.sin(phi)
    cl, sl = np.cos(lam), np.sin(lam)
    north = np.stack((-sp * cl, -sp * sl, cp), axis=-1)
    east = np.stack((-sl, cl, np.zeros_like(phi)), axis=-1)
    down = np.stack((-cp * cl, -cp * sl, -sp), axis=-1)
    return np.stack((north, east, down), axis=-2)


def _cartesian(latitude, longitude, height, c00, spin):
    """Independent geodetic position and analytic potential gradient."""
    phi, lam = np.deg2rad(latitude), np.deg2rad(longitude)
    e2 = F * (2 - F)
    n = A / np.sqrt(1 - e2 * np.sin(phi) ** 2)
    xyz = np.stack(
        (
            (n + height) * np.cos(phi) * np.cos(lam),
            (n + height) * np.cos(phi) * np.sin(lam),
            (n * (1 - e2) + height) * np.sin(phi),
        ),
        axis=-1,
    )
    radius = np.linalg.norm(xyz, axis=-1)
    dot = xyz @ DIPOLE
    # ICGEM 2023 static, real fully normalized phase-free convention:
    # degree one contributes sqrt(3) (C11 X + S11 Y + C10 Z)/r.
    # V = GM C00/r + GM R sqrt(3) (d dot xyz)/r**3.
    k = GM * R * np.sqrt(3)
    potential = GM * c00 / radius + k * dot / radius**3
    grav = -GM * c00 * xyz / radius[..., None] ** 3 + k * (
        DIPOLE / radius[..., None] ** 3
        - 3 * dot[..., None] * xyz / radius[..., None] ** 5
    )
    centrifugal = spin**2 * xyz * np.array([1, 1, 0])
    return potential, (grav, centrifugal, grav + centrifugal)


def _assert_close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=ATOL)


@pytest.fixture
def rectangular():
    lat = np.array([90.0, 27.0, -43.0, -90.0])
    lon = np.array([-180.0, -73.0, 12.0, 125.0, 180.0])
    height = np.array(
        [
            [0.4, 0.4, 0.4, 0.4, 0.4],
            [0.2, 0.5, 0.8, 0.1, 0.2],
            [0.7, 0.1, 0.4, 0.6, 0.7],
            [0.9, 0.9, 0.9, 0.9, 0.9],
        ]
    )
    mask = np.zeros(height.shape, dtype=bool)
    mask[0, 2] = mask[1, 0] = mask[2, 3] = mask[3, 4] = True
    geo = dict(
        ellipsoid=Ellipsoid("Synthetic flattened", "Earth", A * u.m, F),
        frame="F",
        epoch=Epoch(2451545, scale="tt"),
    )
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    ids = tuple(f"visit-{i}" for i in range(la.size))
    points = paired_sites(
        ids, la.ravel() * u.deg, lo.ravel() * u.deg, height.ravel() * u.m, **geo
    )
    sites = FieldSites(dict(zip(ids, points, strict=True)))
    # Different explicit site meridians yield different N/E at the same pole.
    # We must compare physical Cartesian vectors, not the raw NED columns.
    meridian = np.where(np.abs(la) == 90, (lo + 90 + 180) % 360 - 180, lo)
    poles = {
        key: angle * u.deg
        for key, y, angle in zip(ids, la.ravel(), meridian.ravel(), strict=True)
        if abs(y) == 90
    }
    return lat, lon, height, mask, geo, sites, poles, meridian


def _model(c00):
    return GlobalGravityModel(
        name="Synthetic tilted dipole",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=GM * u.m**3 / u.s**2,
        radius=R * u.m,
        coefficients=Harmonics([c00, DIPOLE[2], DIPOLE[0]], [0, 0, DIPOLE[1]]),
    )


@pytest.mark.parametrize("c00", [0.0, 1.0])
@pytest.mark.parametrize("spin", [0.0, 0.17])
def test_physical_parity(rectangular, c00, spin):
    lat, lon, h, mask, geo, sites, poles, meridian = rectangular
    model = _model(c00)
    omega = None if spin == 0 else spin * u.rad / u.s
    kw = dict(tide_system="zero-tide", omega=omega)
    grid = model.evaluate_grid(
        lat * u.deg,
        lon * u.deg,
        h * u.m,
        **geo,
        **kw,
        mask=mask,
        opt_in=True,
        block_size=3,
    )
    paired = model.evaluate_sites(
        sites, **kw, mask=mask.ravel(), pole_longitudes=poles, block_size=7
    )
    assert grid.model is paired.model is model
    assert grid.ellipsoid == geo["ellipsoid"]
    assert grid.frame == geo["frame"] and grid.epoch == geo["epoch"]
    assert grid.tide_system == kw["tide_system"]
    assert grid.axes == ("latitude", "longitude")
    assert grid.components == ("north", "east", "down")
    assert set(grid.sampling) == {"paired"}
    assert grid.ids.shape == h.shape == (4, 5)
    np.testing.assert_array_equal(grid.ids.ravel(), tuple(map(str, range(h.size))))
    np.testing.assert_array_equal(grid.latitude.m_as(u.deg), lat)
    np.testing.assert_array_equal(grid.longitude.m_as(u.deg), lon)
    np.testing.assert_array_equal(grid.height.m_as(u.m), h)
    np.testing.assert_array_equal(grid.mask, mask)
    assert paired.ids == sites.ids
    assert paired.mask == tuple(mask.ravel())
    active = tuple(key for key, missing in zip(sites.ids, mask.ravel()) if not missing)
    assert paired.gravitational_potential.active.ids == active
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    expected_v, expected_vectors = _cartesian(la, lo, h, c00, spin)
    potential_unit = u.m**2 / u.s**2
    gv = grid.gravitational_potential.nominal.m_as(potential_unit)
    sv = paired.gravitational_potential.values.nominal.m_as(potential_unit)
    _assert_close(gv, expected_v)
    _assert_close(sv.reshape(h.shape), expected_v)
    _assert_close(gv.ravel(), sv)
    _assert_close(grid.gravitational_potential.values.nominal.m_as(potential_unit), sv)
    _assert_close(gv[:, 0], gv[:, -1])

    grid_basis = _basis(la, lo)
    site_basis = _basis(la, meridian)
    accel_unit = u.m / u.s**2
    for name, expected in zip(
        (
            "gravitational_acceleration",
            "centrifugal_acceleration",
            "total_acceleration",
        ),
        expected_vectors,
        strict=True,
    ):
        grid_samples, site_samples = getattr(grid, name), getattr(paired, name)
        assert site_samples.frame == "NED"
        for sample in site_samples.components:
            assert sample.ids == paired.ids and sample.mask == paired.mask
            assert sample.active.ids == active
        gn = np.stack([c.nominal.m_as(accel_unit) for c in grid_samples], axis=-1)
        sn = np.stack(
            [c.values.nominal.m_as(accel_unit) for c in site_samples.components],
            axis=-1,
        ).reshape(*h.shape, 3)
        for i, c in enumerate(grid_samples):
            assert c.shape == h.shape
            _assert_close(c.values.nominal.m_as(accel_unit), gn[..., i].ravel())
        # NED rows are basis vectors; multiply by their coefficients.
        gx = np.einsum("...i,...ij->...j", gn, grid_basis)
        sx = np.einsum("...i,...ij->...j", sn, site_basis)
        _assert_close(gx, expected)
        _assert_close(sx, expected)
        _assert_close(gx, sx)
        _assert_close(gx[:, 0], gx[:, -1])
        _assert_close(gx[[0, 3]], np.broadcast_to(gx[[0, 3], :1], (2, 5, 3)))
        if name == "gravitational_acceleration":
            # Both poles have nonzero horizontal gradient; changing the
            # meridian must actually change the local components.
            assert np.all(np.linalg.norm(gn[[0, 3], :, :2], axis=-1) > 1e-3)
            assert np.all(np.linalg.norm(gn[[0, 3]] - sn[[0, 3]], axis=-1) > 1e-3)
        if name == "centrifugal_acceleration" and spin == 0:
            np.testing.assert_array_equal(gn, 0)
            np.testing.assert_array_equal(sn, 0)


def test_invalid_physical_boundaries(rectangular):
    lat, lon, h, mask, geo, sites, poles, _ = rectangular
    model = _model(1.0)
    missing_meridian = dict(poles)
    missing_meridian.pop(next(iter(poles)))
    with pytest.raises(ValueError):
        model.evaluate_sites(
            sites,
            tide_system="zero-tide",
            mask=mask.ravel(),
            pole_longitudes=missing_meridian,
        )
    with pytest.raises(ValueError):
        model.evaluate_grid(
            lat * u.deg,
            lon * u.deg,
            h.T * u.m,
            **geo,
            tide_system="zero-tide",
            mask=mask,
        )
