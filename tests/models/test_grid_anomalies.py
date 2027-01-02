"""Independent monopole and fully normalised dipole grid controls."""

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.gravity import LevelEllipsoid
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch
from thegeodesy.referencing.heights import Height, VerticalReference

from pygeoid.models import GlobalGravityModel, GravityReference
from pygeoid.models._spherical_grid import _spherical_grid

GM = u.m**3 / u.s**2
ACC = u.m / u.s**2
POT = u.m**2 / u.s**2
E = Ellipsoid("S", "Earth", 2 * u.m, 0)
T = Epoch(2451545, scale="tt")
VR = VerticalReference("ellipsoidal", "F", "zero-tide")
REF = GravityReference(
    LevelEllipsoid(E, 4 * GM, 0 * u.rad / u.s),
    radius=7 * u.m,
    u0=2 * POT,
    epoch=T,
    tide_system="zero-tide",
    datum="D",
    provenance="synthetic",
)
LAT = [0, 45, 90] * u.deg
LON = [0, 90, 360] * u.deg
MASK = np.array([[False, False, False], [False, True, False], [False, False, False]])
GRID = dict(ellipsoid=E, frame="F", epoch=T, tide_system="zero-tide", mask=MASK)
KW = dict(reference=REF, vertical_reference=VR, include_zero_degree=True, datum="D")


def model(gm=4):
    return GlobalGravityModel(
        name="dipole",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=gm * GM,
        radius=3 * u.m,
        coefficients=Harmonics([1, 0.03, 0.04], [0, 0, -0.02]),
    )


@pytest.mark.parametrize("height", [0, 2])
@pytest.mark.parametrize("gm", [4, 6])
def test_analytic_radial_and_fixed_height(height, gm):
    grid = model(gm).evaluate_grid(LAT, LON, height * u.m, **GRID)
    z = grid.height_anomaly_zero(**KW)
    d = grid.gravity_disturbance_sa(**KW)
    a = grid.gravity_anomaly_sa(**KW)
    phi, lon = np.meshgrid(LAT.m_as(u.rad), LON.m_as(u.rad), indexing="ij")
    radial = np.stack(
        [np.cos(phi) * np.cos(lon), np.cos(phi) * np.sin(lon), np.sin(phi)], axis=-1
    )
    moment = gm * 3 * np.sqrt(3) * np.array([0.04, -0.02, 0.03])
    r = 2 + height
    dot = radial @ moment
    # T=(GM-4)/r + p.e_r/r². The transverse gradient is nonzero.
    assert np.linalg.norm(moment - dot[0, 0] * radial[0, 0]) > 0
    expected = [
        (gm - 4) / 2 + dot / 4,
        (gm - 4) / r**2 + 2 * dot / r**3,
        np.full(MASK.shape, -(gm - 4) / r**2),
    ]
    for result, truth, unit, h in zip(
        (z, d, a), expected, (u.m, ACC, ACC), (0, height, height), strict=True
    ):
        assert result.samples.mask == tuple(MASK.ravel())
        assert result.samples.ids == tuple(map(str, range(MASK.size)))
        assert np.isnan(result.nominal.m_as(unit)[MASK]).all()
        np.testing.assert_allclose(
            result.nominal.m_as(unit)[~MASK], truth[~MASK], atol=2e-14, rtol=0
        )
        np.testing.assert_allclose(
            result.surface.effective_height.active.values.nominal.m_as(u.m),
            h,
            atol=1e-14,
            rtol=0,
        )
    if gm == 4:
        np.testing.assert_array_equal(a.nominal.m_as(ACC)[~MASK], 0)


def test_matching_effective_surfaces_and_independence():
    m = model()
    grids = [m.evaluate_grid(LAT, LON, h * u.m, **GRID) for h in (0, 2)]
    zeros = [g.height_anomaly_zero(**KW) for g in grids]
    np.testing.assert_array_equal(
        zeros[0].difference(zeros[1]).active.values.nominal.m_as(u.m), 0
    )
    for name in ("gravity_disturbance_sa", "gravity_anomaly_sa"):
        left, right = [getattr(g, name)(**KW) for g in grids]
        with pytest.raises(ValueError, match="effective positions"):
            left.difference(right)
        np.testing.assert_array_equal(
            left.difference(left).active.values.nominal.m_as(ACC), 0
        )
    # Independently editable six gravitational channels must not move the
    # fixed ellipsoid support of the Bruns ratio.
    names = (
        "potential",
        "inward",
        "magnitude",
        "gradient_x",
        "gradient_y",
        "gradient_z",
    )
    for i, name in enumerate(names):
        heights = {
            key: Height((i + 1 if key == name else 0) * u.m, VR) for key in names
        }
        outputs = _spherical_grid(
            m, LAT, LON, sphere_radius=5 * u.m, heights=heights, reference=VR, **GRID
        )
        np.testing.assert_allclose(
            outputs[name].surface.effective_height.active.values.nominal.m_as(u.m),
            i + 1,
            atol=1e-14,
            rtol=0,
        )
        np.testing.assert_array_equal(
            m.evaluate_grid(LAT, LON, (i + 1) * u.m, **GRID)
            .height_anomaly_zero(**KW)
            .difference(zeros[0])
            .active.values.nominal.m_as(u.m),
            0,
        )


def test_mask_and_explicit_conventions():
    m = model(6)
    grid = m.evaluate_grid(
        LAT, LON, 2 * u.m, **(GRID | {"mask": np.ones(MASK.shape, bool)})
    )
    for name in ("height_anomaly_zero", "gravity_disturbance_sa", "gravity_anomaly_sa"):
        out = getattr(grid, name)(**KW)
        assert all(out.samples.mask) and np.isnan(out.nominal.magnitude).all()
        with pytest.raises(ValueError):
            getattr(grid, name)(**(KW | {"datum": "wrong"}))
        with pytest.raises(ValueError):
            getattr(grid, name)(**(KW | {"block_size": 0}))
    with pytest.raises(ValueError):
        grid.height_anomaly_zero(**KW, w0=np.nan * POT)
    grid = m.evaluate_grid(LAT, LON, 2 * u.m, **GRID)
    off = grid.height_anomaly_zero(**KW, w0=3 * POT)
    raw = grid.height_anomaly_zero(**KW)
    np.testing.assert_allclose(
        (off.samples.values - raw.samples.values).nominal.m_as(u.m)[~MASK.ravel()],
        -1,
        atol=1e-14,
        rtol=0,
    )
    without = grid.gravity_anomaly_sa(**(KW | {"include_zero_degree": False}))
    np.testing.assert_array_equal(without.nominal.m_as(ACC)[~MASK], 0)


def test_oblate_geocentric_projection():
    e = Ellipsoid("O", "Earth", 2 * u.m, 0.2)
    ref = GravityReference(
        LevelEllipsoid(e, 4 * GM, 0 * u.rad / u.s),
        radius=3 * u.m,
        u0=2 * POT,
        epoch=T,
        tide_system="zero-tide",
        datum="D",
        provenance="synthetic",
    )
    # Through degree one the normal expansion contains only its monopole.
    # At this oblate mid-latitude the geodetic normal is not radial.
    y, x = np.pi / 4, np.pi / 6
    for h in (0, 2):
        g = model().evaluate_grid(
            [y] * u.rad,
            [x] * u.rad,
            h * u.m,
            **(GRID | {"ellipsoid": e, "mask": [[False]]}),
        )
        ratio = (1 - 0.2) ** 2
        n = 2 / np.sqrt(1 - (1 - ratio) * np.sin(y) ** 2)
        p = np.array(
            [
                (n + h) * np.cos(y) * np.cos(x),
                (n + h) * np.cos(y) * np.sin(x),
                (ratio * n + h) * np.sin(y),
            ]
        )
        r = np.linalg.norm(p)
        q = 4 * 3 * np.sqrt(3) * np.array([0.04, -0.02, 0.03])
        exact = 2 * np.dot(p, q) / r**4
        kw = KW | {"reference": ref}
        got = g.gravity_disturbance_sa(**kw)
        np.testing.assert_allclose(got.nominal.m_as(ACC), [[exact]], atol=2e-14, rtol=0)
        np.testing.assert_array_equal(
            g.gravity_anomaly_sa(**kw).nominal.m_as(ACC), [[0]]
        )
