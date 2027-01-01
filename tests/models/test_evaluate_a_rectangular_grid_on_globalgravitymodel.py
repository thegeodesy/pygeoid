from math import factorial

import numpy as np
import pytest
from thegeodesy import gravity, u
from thegeodesy.fields import FieldSites
from thegeodesy.geometry import Ellipsoid, paired_sites
from thegeodesy.metrology import Quantity
from thegeodesy.numerics import Harmonics, harmonic_index
from thegeodesy.referencing import Epoch

from pygeoid.models import GlobalGravityModel


def geometry():
    return dict(
        ellipsoid=Ellipsoid("Synthetic", "Earth", 2 * u.m, 0),
        frame="F",
        epoch=Epoch(2451545, scale="tt"),
        tide_system="zero-tide",
    )


def model(degree=0):
    c = np.zeros((degree + 1) * (degree + 2) // 2)
    s = np.zeros_like(c)
    c[0] = 1
    if degree:
        c[harmonic_index(degree, degree)] = 0.02
        s[harmonic_index(degree, degree)] = -0.013
    return GlobalGravityModel(
        name="Control",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics(c, s),
    )


def sites_for(lat, lon, height, kw):
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    h = np.broadcast_to(height, la.shape)
    ids = tuple(map(str, range(la.size)))
    sites = paired_sites(
        ids,
        la.ravel() * u.deg,
        lo.ravel() * u.deg,
        h.ravel() * u.m,
        ellipsoid=kw["ellipsoid"],
        frame=kw["frame"],
        epoch=kw["epoch"],
    )
    poles = {
        k: ((x + 180) % 360 - 180) * u.deg
        for k, y, x in zip(ids, la.ravel(), lo.ravel(), strict=True)
        if abs(y) == 90
    }
    return FieldSites(dict(zip(ids, sites, strict=True))), poles


@pytest.mark.parametrize("origin", [20, 180])
def test_coarse_ring_above_nyquist_and_polar_meridians(origin):
    m = model(4)
    lat = np.array([90, 32, -47, -90])
    lon = origin + np.arange(3) * 180
    kw = geometry()
    mask = np.zeros((len(lat), len(lon)), bool)
    omega = 0.2 * u.rad / u.s
    args = (lat * u.deg, lon * u.deg, 0.4 * u.m)
    paired = m.evaluate_grid(*args, **kw, mask=mask, omega=omega, block_size=2)
    ring = m.evaluate_grid(
        *args, **kw, mask=mask, omega=omega, opt_in=True, block_size=3
    )
    assert ring.sampling == (
        ("ring",) * 4
        if hasattr(gravity, "evaluate_harmonic_rings")
        else ("paired",) * 4
    )
    sites, poles = sites_for(lat, lon, 0.4, kw)
    ref = m.evaluate_sites(
        sites,
        mask=mask.ravel(),
        tide_system=kw["tide_system"],
        pole_longitudes=poles,
        omega=omega,
    )
    np.testing.assert_array_equal(ring.latitude.m_as(u.deg), lat)
    np.testing.assert_array_equal(ring.longitude.m_as(u.deg), lon)
    np.testing.assert_array_equal(ring.ids.ravel(), ref.ids)
    assert ring.axes == ("latitude", "longitude")
    assert ring.components == ("north", "east", "down")
    assert ring.epoch == kw["epoch"] and ring.frame == "F"
    assert ring.tide_system == kw["tide_system"]
    np.testing.assert_array_equal(ring.height.m_as(u.m), np.full(mask.shape, 0.4))

    # Independent fully normalized sectorial degree-four expression.
    # P_nn = (2n-1)!! sqrt(2(2n+1)/(2n)!) cos(phi)^n.
    n = 4
    factor = 105 * np.sqrt(2 * (2 * n + 1) / factorial(2 * n))
    phi, lam = np.deg2rad(lat[:, None]), np.deg2rad(lon[None, :])
    expected = (
        4
        / 2.4
        * (
            1
            + (2 / 2.4) ** n
            * factor
            * np.cos(phi) ** n
            * (0.02 * np.cos(n * lam) - 0.013 * np.sin(n * lam))
        )
    )
    for out in (paired, ring):
        potential = out.gravitational_potential.nominal.m_as(u.m**2 / u.s**2)
        np.testing.assert_allclose(potential, expected, atol=3e-14, rtol=0)
        np.testing.assert_allclose(
            potential.ravel(),
            ref.gravitational_potential.values.nominal.m_as(u.m**2 / u.s**2),
            atol=3e-14,
            rtol=0,
        )
        for name in (
            "gravitational_acceleration",
            "centrifugal_acceleration",
            "total_acceleration",
        ):
            for component, reference in zip(
                getattr(out, name), getattr(ref, name).components, strict=True
            ):
                np.testing.assert_allclose(
                    component.nominal.m_as(u.m / u.s**2).ravel(),
                    reference.values.nominal.m_as(u.m / u.s**2),
                    atol=4e-14,
                    rtol=0,
                )
    # Seam nodes remain distinct, and physically agree.
    np.testing.assert_array_equal(ring.ids[:, 0] == ring.ids[:, -1], False)
    np.testing.assert_allclose(
        ring.total_acceleration[2].nominal.magnitude[:, 0],
        ring.total_acceleration[2].nominal.magnitude[:, -1],
        atol=4e-14,
        rtol=0,
    )


def test_variable_heights_masks_and_signed_spin():
    lat = np.array([90, 0, -30])
    lon = np.array([180, 0, -180])
    height = np.arange(9).reshape(3, 3) / 4
    mask = np.eye(3, dtype=bool)
    omega = Quantity(0.2 * u.rad / u.s, uncertainty=0.01)
    m = model()
    kw = geometry()
    out = m.evaluate_grid(
        lat * u.deg,
        lon * u.deg,
        height * u.m,
        **kw,
        mask=mask,
        omega=omega,
        opt_in=True,
        block_size=2,
    )
    assert set(out.sampling) == {"paired"}
    np.testing.assert_array_equal(out.mask, mask)
    r = 2 + height
    phi = np.deg2rad(lat[:, None])
    np.testing.assert_allclose(
        out.gravitational_potential.nominal.magnitude, 4 / r, atol=2e-14, rtol=0
    )
    np.testing.assert_allclose(
        out.total_acceleration[2].nominal.magnitude,
        4 / r**2 - 0.04 * r * np.cos(phi) ** 2,
        atol=2e-14,
        rtol=0,
    )
    np.testing.assert_allclose(
        out.total_acceleration[2].values.uncertainty.std.magnitude.reshape(r.shape),
        0.004 * r * np.cos(phi) ** 2,
        atol=2e-14,
        rtol=0,
    )
    sites, poles = sites_for(lat, lon, height, kw)
    ref = m.evaluate_sites(
        sites,
        mask=mask.ravel(),
        pole_longitudes=poles,
        tide_system=kw["tide_system"],
        omega=omega,
    )
    np.testing.assert_allclose(
        out.total_acceleration[2].values.nominal.magnitude,
        ref.total_acceleration.components[2].values.nominal.magnitude,
        atol=2e-14,
        rtol=0,
    )


@pytest.mark.parametrize(
    "change",
    [
        {"mask": [[False]]},
        {"tide_system": "mean-tide"},
        {"frame": "M"},
        {"block_size": 0},
        {"opt_in": "yes"},
        {"omega": -1 * u.rad / u.s},
    ],
)
def test_invalid_metadata(change):
    kw = geometry() | dict(mask=[[False, False]])
    with pytest.raises((ValueError, TypeError)):
        model().evaluate_grid([0] * u.deg, [0, 180] * u.deg, 0 * u.m, **(kw | change))


def test_order_one_at_pole_on_ellipsoid():
    # An order-one term has nonzero horizontal gradient at the exact pole.
    # A seam must not erase the distinct declared local meridians.
    m = model(1)
    lat = np.array([90, 40, -90])
    lon = np.array([180, 270, 360, 450, 540])
    kw = geometry() | dict(
        ellipsoid=Ellipsoid("Synthetic flattened", "Earth", 2 * u.m, 0.1)
    )
    mask = np.zeros((len(lat), len(lon)), bool)
    sites, poles = sites_for(lat, lon, 0.4, kw)
    ref = m.evaluate_sites(
        sites,
        mask=mask.ravel(),
        pole_longitudes=poles,
        tide_system="zero-tide",
        omega=0.2 * u.rad / u.s,
    )
    out = m.evaluate_grid(
        lat * u.deg,
        lon * u.deg,
        0.4 * u.m,
        **kw,
        mask=mask,
        opt_in=True,
        block_size=5,
        omega=0.2 * u.rad / u.s,
    )
    assert abs(out.gravitational_acceleration[0].nominal.magnitude[0, 0]) > 1e-3
    assert abs(out.gravitational_acceleration[1].nominal.magnitude[0, 0]) > 1e-3
    for a, b in zip(
        out.total_acceleration, ref.total_acceleration.components, strict=True
    ):
        np.testing.assert_allclose(
            a.nominal.magnitude.ravel(),
            b.values.nominal.magnitude,
            atol=5e-14,
            rtol=0,
        )


@pytest.mark.parametrize("dtype, meridian", [(np.int8, 95), (np.uint16, 270)])
def test_polar_meridian_in_integer_degrees(dtype, meridian):
    # Wrapping the polar meridian must not overflow the input storage type.
    field = model(1)
    kw = geometry() | dict(mask=[[False]])

    def evaluate(kind):
        lon = u.Quantity(np.array([meridian], dtype=kind), u.deg)
        return field.evaluate_grid([90] * u.deg, lon, 1 * u.m, **kw)

    expected = evaluate(float)
    actual = evaluate(dtype)
    for component, control in zip(
        actual.total_acceleration, expected.total_acceleration, strict=True
    ):
        np.testing.assert_array_equal(
            component.nominal.magnitude, control.nominal.magnitude
        )
