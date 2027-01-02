import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.fields import FieldSites
from thegeodesy.geometry import Ellipsoid, paired_sites
from thegeodesy.gravity import LevelEllipsoid
from thegeodesy.metrology import Quantity
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch

from pygeoid.models import GlobalGravityModel, GravityReference
from pygeoid.reductions import GravityAnomaly

ACC = u.m / u.s**2
POT = u.m**2 / u.s**2
GM = 1e7
R = 1000.0
EPOCH = Epoch(2451545, scale="tt")


def fixture(c=(1, 0, 0), *, gm=GM, first_degree=0):
    ellipsoid = Ellipsoid("S", "Earth", R * u.m, 0)
    field = LevelEllipsoid(ellipsoid, GM * u.m**3 / u.s**2, 0 * u.rad / u.s)
    ref = GravityReference(
        field,
        radius=R * u.m,
        u0=GM / R * POT,
        epoch=EPOCH,
        tide_system="zero-tide",
        datum="D",
        provenance="synthetic",
    )
    model = GlobalGravityModel(
        name="S",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=gm * u.m**3 / u.s**2,
        radius=R * u.m,
        coefficients=Harmonics(c, np.zeros(len(c))),
        first_degree=first_degree,
    )
    p = paired_sites(
        ["A", "B"],
        [0, 0] * u.deg,
        [0, 90] * u.deg,
        [100, 200] * u.m,
        ellipsoid=ellipsoid,
        frame="F",
        epoch=EPOCH,
    )
    return model, FieldSites(dict(zip(("a", "b"), p))), ref


def solve(model, sites, ref, **options):
    return GravityAnomaly.from_sites(
        model,
        sites,
        **(
            dict(reference=ref, datum="D", mask=[False, True], pole_longitudes={})
            | options
        ),
    )


def values(rows, unit=ACC):
    return rows.values.nominal.m_as(unit)


def test_monopole_surfaces_and_mgal():
    model, sites, ref = fixture(gm=GM * 1.03)
    out = solve(model, sites, ref)
    r = np.array([1100.0, 1200.0])
    # Physical magnitude at P, linear Bruns offset, then exact normal
    # gravity at independently computed shifted heights. No free-air law.
    zeta = 0.03 * r
    q = r - zeta
    assert out.sites is sites and out.spherical_sites.ids == sites.ids
    np.testing.assert_allclose(out.spherical_sites.radii.nominal.m_as(u.m), R)
    np.testing.assert_allclose(values(out.height_anomaly, u.m), zeta, atol=2e-12)
    np.testing.assert_allclose(values(out.shifted_height, u.m), q - R, atol=2e-12)
    np.testing.assert_allclose(values(out.disturbance), 0.03 * GM / r**2, atol=3e-14)
    np.testing.assert_allclose(
        values(out.anomaly), 1.03 * GM / r**2 - GM / q**2, atol=3e-14
    )
    np.testing.assert_allclose(
        values(out.spherical_disturbance), 0.03 * GM / R**2, atol=3e-14
    )
    np.testing.assert_allclose(
        values(out.spherical_anomaly), -0.03 * GM / R**2, atol=3e-14
    )
    assert out.anomaly.values.nominal.units == u.mGal
    assert values(out.spherical_anomaly, u.mGal)[0] == pytest.approx(-30000)
    for rows in (
        out.anomaly,
        out.disturbance,
        out.spherical_anomaly,
        out.spherical_disturbance,
    ):
        assert rows.ids == sites.ids and rows.mask == (False, True)
    assert solve(model, sites, ref, unit=ACC).anomaly.values.nominal.units == ACC


def test_degree_one_tilt_and_cancellation():
    c11 = 0.02
    model, sites, ref = fixture(c=(1, 0, c11))
    out = solve(model, sites, ref)
    r = np.array([1100.0, 1200.0])
    amp = np.sqrt(3) * c11 * GM * R
    # Fully normalised degree one cosine sectoral: T=A cos(lon)/r².
    t = amp * np.array([1, 0]) / r**2
    east = -amp * np.array([0, 1]) / r**3
    actual = np.hypot(GM / r**2 + 2 * t / r, east)
    gamma = GM / r**2
    q = r - t / gamma
    np.testing.assert_allclose(values(out.disturbance), actual - gamma, atol=3e-14)
    np.testing.assert_allclose(values(out.anomaly), actual - GM / q**2, atol=3e-14)
    assert values(out.disturbance)[1] > 0  # radial disturbance is zero at 90°
    np.testing.assert_allclose(
        values(out.spherical_disturbance), [2 * amp / R**3, 0], atol=3e-14
    )
    np.testing.assert_allclose(values(out.spherical_anomaly), 0, rtol=0, atol=3e-14)


def test_datum_response_and_invalid_options():
    model, sites, ref = fixture()
    w0 = Quantity(GM / R * POT, uncertainty=2)
    out = solve(model, sites, ref, w0=w0)
    source = next(iter(w0.responses))
    r = np.array([1100.0, 1200.0])
    # d zeta / d W0 = -1/gamma; d hQ / d W0 = +1/gamma;
    # d (g-gammaQ)/d W0 = (2 GM/r³)/gamma = 2/r.
    for rows, expected, unit in (
        (out.height_anomaly, -2 * r**2 / GM, u.m),
        (out.shifted_height, 2 * r**2 / GM, u.m),
        (out.anomaly, 4 / r, ACC),
    ):
        actual = rows.values.to(unit).responses[source].toarray()[:, 0]
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-14)
    assert source not in out.disturbance.values.responses
    assert source not in out.spherical_anomaly.values.responses
    for options in (
        dict(unit=u.m),
        dict(datum="X"),
        dict(mask=[False]),
        dict(pole_longitudes={"a": 0 * u.deg}),
    ):
        with pytest.raises((ValueError, TypeError)):
            solve(model, sites, ref, **options)


def test_oblate_rotating_level_surface_radial_projection():
    from thegeodesy.gravity import GRS80

    field = GRS80
    ref = GravityReference(
        field,
        radius=field.a,
        u0=field.surface_potential,
        epoch=EPOCH,
        tide_system="zero-tide",
        datum="D",
        provenance="synthetic",
    )
    model = GlobalGravityModel(
        name="monopole",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=field.gm,
        radius=field.a,
        coefficients=Harmonics([1], [0]),
    )
    p = paired_sites(
        ["north"],
        [45] * u.deg,
        [30] * u.deg,
        [20] * u.km,
        ellipsoid=field.surface,
        frame="F",
        epoch=EPOCH,
    )
    sites = FieldSites({"north": p[0]})
    out = solve(model, sites, ref, mask=[False])
    # Independent ECEF geometry at h=0 and normal gravity on a level
    # ellipsoid (Somigliana). Use centrifugal radial projection explicitly.
    a = field.a.m_as(u.m)
    b = field.b.m_as(u.m)
    gm = field.gm.m_as(u.m**3 / u.s**2)
    spin = field.omega.m_as(u.rad / u.s)
    ge = field.equatorial_gravity.m_as(ACC)
    gp = field.polar_gravity.m_as(ACC)
    phi = np.pi / 4
    n = a / np.sqrt(1 - (1 - b * b / a / a) * np.sin(phi) ** 2)
    x = n * np.cos(phi)
    z = n * b * b / a / a * np.sin(phi)
    r = np.hypot(x, z)
    gamma = (a * ge * np.cos(phi) ** 2 + b * gp * np.sin(phi) ** 2) / np.hypot(
        a * np.cos(phi), b * np.sin(phi)
    )
    cos_tilt = (x * np.cos(phi) + z * np.sin(phi)) / r
    tr_inward = gm / r**2 - spin**2 * x * x / r - gamma * cos_tilt
    t = gm / r + spin**2 * x * x / 2 - field.surface_potential.m_as(POT)
    assert values(out.spherical_disturbance)[0] == pytest.approx(
        tr_inward, abs=3e-13, rel=0
    )
    assert values(out.spherical_anomaly)[0] == pytest.approx(
        tr_inward - 2 * t / r, abs=3e-13, rel=0
    )
    assert abs(tr_inward - (gm / r**2 - spin**2 * x * x / r - gamma)) > 1e-5


def test_zero_and_incomplete_support():
    model, sites, ref = fixture()
    out = solve(model, sites, ref)
    for rows in (
        out.disturbance,
        out.anomaly,
        out.spherical_disturbance,
        out.spherical_anomaly,
    ):
        np.testing.assert_allclose(values(rows), 0, rtol=0, atol=3e-14)
    model, sites, ref = fixture(c=(0, 0, 0.02), first_degree=1)
    with pytest.raises(ValueError, match="degree-zero"):
        solve(model, sites, ref)
    model, sites, ref = fixture(gm=2 * GM)
    with pytest.raises(ValueError):
        solve(model, sites, ref)
