"""Independent rectangular potential, magnitude and residual curvature controls."""

from dataclasses import replace

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.metrology import Quantity
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch

from pygeoid.models import GlobalGravityModel


def model():
    return GlobalGravityModel(
        name="M",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics([1, 0, 0, 0, 0.07, 0.04], [0, 0, 0, 0, -0.02, -0.03]),
    )


def geometry():
    return dict(
        ellipsoid=Ellipsoid("E", "Earth", 2 * u.m, 0.2),
        frame="F",
        epoch=Epoch(2451545, scale="tt"),
        tide_system="zero-tide",
    )


def options(m, g):
    return dict(
        reference_epoch=g["epoch"],
        datum="D",
        reference_datum="D",
        min_degree=0,
        max_degree=2,
        gm=m.gm,
        radius=m.radius,
        complete=(True, True),
        slab_size=1,
        block_size=3,
    )


@pytest.mark.parametrize("varying", [False, True])
def test_curvature_at_actual_geocentric_radius(varying):
    m = model()
    reference = replace(m, coefficients=Harmonics([0.5, 0, 0, 0, 0, 0], [0] * 6))
    # Same reference under different constants, exercising physical alignment.
    reference = reference.with_reference(gm=8 * u.m**3 / u.s**2, radius=1 * u.m)
    lat = np.array([90, 35, -50, -90])
    lon = np.array([23, 203, 383])
    shape = (4, 3)
    h = np.repeat(np.array([0.5, 0.75, 1.0, 1.25])[:, None], 3, axis=1)
    if varying:
        h[:, 1] += 0.25
    mask = np.zeros(shape, bool)
    if varying:
        mask[1, 1] = True
        mask[3] = True
    g = geometry()
    out = m.evaluate_grid(
        lat * u.deg, lon * u.deg, h * u.m, **g, mask=mask, omega=0.2 * u.rad / u.s
    )
    args = options(m, g)
    # Independent geodetic-to-geocentric formula and fully normalised P21/P22.
    y, x = np.deg2rad(lat[:, None]), np.deg2rad(lon[None, :])
    e2 = 0.2 * (2 - 0.2)
    N = 2 / np.sqrt(1 - e2 * np.sin(y) ** 2)
    rho = (N + h) * np.cos(y)
    z = ((1 - e2) * N + h) * np.sin(y)
    r = np.hypot(rho, z)
    phi = np.arctan2(z, rho)
    angular = np.sqrt(15) * np.sin(phi) * np.cos(phi) * (
        0.07 * np.cos(x) - 0.02 * np.sin(x)
    ) + np.sqrt(15) / 2 * np.cos(phi) ** 2 * (
        0.04 * np.cos(2 * x) - 0.03 * np.sin(2 * x)
    )
    T0 = 2 / r
    T2 = 4 / r * (2 / r) ** 2 * angular
    expected = 1e9 * (2 * T0 + 12 * T2) / r**2
    actual = out.radial_curvature(reference, **args)
    assert actual.units == u.E
    assert np.isnan(actual.magnitude[mask]).all()
    np.testing.assert_allclose(
        actual.magnitude[~mask], expected[~mask], atol=4e-6, rtol=0
    )
    # Separate explicitly selected monopole and tesseral degree bands.
    monopole = out.radial_curvature(reference, **(args | {"max_degree": 0}))
    tesseral = out.radial_curvature(reference, **(args | {"min_degree": 2}))
    np.testing.assert_allclose(
        monopole.magnitude[~mask], (1e9 * 2 * T0 / r**2)[~mask], atol=4e-6, rtol=0
    )
    np.testing.assert_allclose(
        tesseral.magnitude[~mask], (1e9 * 12 * T2 / r**2)[~mask], atol=4e-6, rtol=0
    )
    np.testing.assert_allclose(
        out.gravitational_potential.nominal.magnitude, 4 / r + T2, atol=4e-14, rtol=0
    )
    np.testing.assert_array_equal(out.ids, np.arange(12).astype(str).reshape(shape))
    np.testing.assert_array_equal(out.mask, mask)
    np.testing.assert_allclose(
        actual.magnitude[:, 0],
        actual.magnitude[:, -1],
        atol=4e-6,
        rtol=0,
        equal_nan=True,
    )
    # Identical coefficient fields cancel before synthesis; masks remain gaps.
    zero = out.radial_curvature(m, **args)
    np.testing.assert_array_equal(zero.magnitude[~mask], 0)
    assert np.isnan(zero.magnitude[mask]).all()
    unspun = m.evaluate_grid(lat * u.deg, lon * u.deg, h * u.m, **g, mask=mask)
    np.testing.assert_array_equal(
        actual.magnitude, unspun.radial_curvature(reference, **args).magnitude
    )


def test_magnitudes_and_shared_spin_response():
    m = replace(model(), coefficients=Harmonics([1], [0]))
    g = geometry() | {"ellipsoid": Ellipsoid("sphere", "Earth", 2 * u.m, 0)}
    spin = Quantity(0.2 * u.rad / u.s, uncertainty=0.01)
    out = m.evaluate_grid(
        [0, 90] * u.deg,
        [0, 180] * u.deg,
        1 * u.m,
        **g,
        mask=[[False, True], [False, False]],
        omega=spin,
    )
    np.testing.assert_allclose(
        out.gravitation().nominal.m_as(u.m / u.s**2), 4 / 9, atol=2e-15, rtol=0
    )
    np.testing.assert_allclose(
        out.gravity().nominal.m_as(u.m / u.s**2),
        [[4 / 9 - 0.12] * 2, [4 / 9] * 2],
        atol=2e-15,
        rtol=0,
    )
    np.testing.assert_allclose(
        out.gravity().values.uncertainty.std.m_as(u.m / u.s**2),
        [0.012, 0.012, 0, 0],
        atol=2e-15,
        rtol=0,
    )
    assert out.gravity().shape == out.mask.shape
    np.testing.assert_array_equal(out.mask, [[False, True], [False, False]])


@pytest.mark.parametrize(
    "changes",
    [
        {"reference_epoch": Epoch(2451546, scale="tt")},
        {"reference_datum": "other"},
        {"complete": (True, False)},
        {"min_degree": 3},
        {"slab_size": 0},
    ],
)
def test_invalid_reference_or_geometry(changes):
    m = model()
    g = geometry()
    out = m.evaluate_grid(
        [0] * u.deg, [0, 180] * u.deg, 1 * u.m, **g, mask=[[False, False]]
    )
    with pytest.raises(ValueError):
        out.radial_curvature(m, **(options(m, g) | changes))
    with pytest.raises(ValueError):
        out.radial_curvature(replace(m, tide_system="mean-tide"), **options(m, g))


def test_noncollinear_norm_and_complete_missing_support():
    m = model()
    g = geometry()
    out = m.evaluate_grid(
        [35] * u.deg,
        [70] * u.deg,
        1 * u.m,
        **g,
        mask=[[False]],
        omega=0.2 * u.rad / u.s,
    )
    uacc = u.m / u.s**2
    grav = np.array(
        [a.nominal.m_as(uacc)[0, 0] for a in out.gravitational_acceleration]
    )
    centrifugal = np.array(
        [a.nominal.m_as(uacc)[0, 0] for a in out.centrifugal_acceleration]
    )
    actual = out.gravity().nominal.m_as(uacc)[0, 0]
    assert actual == pytest.approx(np.linalg.norm(grav + centrifugal), abs=2e-15, rel=0)
    assert abs(actual - (np.linalg.norm(grav) + np.linalg.norm(centrifugal))) > 1e-2
    missing = m.evaluate_grid([35] * u.deg, [70] * u.deg, 1 * u.m, **g, mask=[[True]])
    assert np.isnan(missing.radial_curvature(m, **options(m, g)).magnitude).all()
    np.testing.assert_array_equal(
        missing.gravitation().nominal.magnitude, missing.gravity().nominal.magnitude
    )


def test_exact_and_uncertain_zero_magnitude():
    m = replace(model(), gm=2 * u.m**3 / u.s**2, coefficients=Harmonics([1], [0]))
    g = geometry() | {"ellipsoid": Ellipsoid("sphere", "Earth", 2 * u.m, 0)}
    kw = dict(**g, mask=[[False]])
    args = ([0] * u.deg, [0] * u.deg, 0 * u.m)
    out = m.evaluate_grid(*args, **kw, omega=0.5 * u.rad / u.s)
    assert out.gravity().nominal.magnitude.item() == 0
    unstable = m.evaluate_grid(
        *args, **kw, omega=Quantity(0.5 * u.rad / u.s, uncertainty=0.01)
    )
    with pytest.raises(ValueError, match="Uncertain zero"):
        unstable.gravity()
