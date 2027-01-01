from dataclasses import replace
from math import pi

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.fields import FieldSites
from thegeodesy.geometry import Ellipsoid, Position, Site
from thegeodesy.metrology import Quantity
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch

from pygeoid.models import GravityModel
from pygeoid.models._shell_reference import _shell_reference

G = 6.67430e-11 * u.m**3 / (u.kg * u.s**2)
P = u.m**2 / u.s**2
ACC = u.m / u.s**2
RHO = u.kg / u.m**3
IDS = ("equator", "pole", "mid", "omitted")


def setup():
    model = GravityModel(
        name="control",
        body="Synthetic",
        frame="F",
        tide_system=None,
        gm=9 * u.m**3 / u.s**2,
        radius=4 * u.m,
        coefficients=Harmonics([1, 0, 0.1], [0, 0, 0]),
    )
    ellipsoid = Ellipsoid("shape", "Synthetic", 2 * u.m, 0.1)
    epoch = Epoch(2451545, scale="tt")
    points = (
        Position.from_geodetic(
            0 * u.deg, 30 * u.deg, 4 * u.m, ellipsoid=ellipsoid, frame="F", epoch=epoch
        ),
        Position.from_geodetic(
            90 * u.deg, 0 * u.deg, 5 * u.m, ellipsoid=ellipsoid, frame="F", epoch=epoch
        ),
        Position.from_spherical(
            -30 * u.deg,
            120 * u.deg,
            8 * u.m,
            ellipsoid=ellipsoid,
            frame="F",
            epoch=epoch,
        ),
        Position.from_spherical(
            0 * u.deg, 0 * u.deg, 1 * u.m, ellipsoid=ellipsoid, frame="F", epoch=epoch
        ),
    )
    sites = FieldSites(
        dict(
            zip(
                IDS, [Site(k, p) for k, p in zip(IDS, points, strict=True)], strict=True
            )
        )
    )
    density = Harmonics([2.5, 0, 0, 0, 0, 0.04], [0, 0, 0, 0, 0, -0.025])
    kw = dict(
        density_unit=u.g / u.cm**3,
        density_body="Synthetic",
        density_frame="F",
        density_source="density edition",
        normalisation="4pi",
        complete=True,
        tide_system=None,
        thickness=0.5 * u.m,
        G=G,
        mask=[False, False, False, True],
        block_size=2,
    )
    return model, sites, density, (("small", 3 * u.m), ("large", 5 * u.m)), kw


def test_labelled_independent_radii_mass_and_field_controls():
    model, sites, density, shells, kw = setup()
    result = _shell_reference(model, sites, density, shells, **kw)
    assert result.ids == IDS and result.model is model and result.sites is sites
    assert result.model_radius == 4 * u.m and result.shape_radius == 2 * u.m
    assert result.density_source == "density edition"
    assert result.thickness == 0.5 * u.m and result.gravitational_constant == G
    assert result.density_mean.m_as(RHO) == pytest.approx(2500, abs=2e-12, rel=0)
    assert [s.label for s in result.shells] == ["small", "large"]
    assert [s.radius.m_as(u.m) for s in result.shells] == [3, 5]
    np.testing.assert_array_equal(result.missing, [False, False, False, True])

    # Geometry from the independent surface radii: equator h+a=6,
    # pole h+b=6.8 and explicit spherical radial coordinate 8 m.
    r = np.array([6.0, 6.8, 8.0])
    phi = np.deg2rad([0, 90, -30])
    lam = np.deg2rad([30, 0, 120])
    # Analytic normalized P22 and degree-zero angular density.
    rho2 = (
        np.sqrt(15)
        / 2
        * np.cos(phi) ** 2
        * (40 * np.cos(2 * lam) - 25 * np.sin(2 * lam))
    )
    np.testing.assert_allclose(
        result.density.m_as(RHO)[:3], 2500 + rho2, rtol=0, atol=2e-12
    )
    # Background uses only model R=4, not ellipsoid a=2 or shell radius.
    dipole = np.sqrt(3) * np.cos(phi) * np.cos(lam) * 0.1 * 4 / r
    np.testing.assert_allclose(
        result.model_potential.m_as(P)[:3], 9 / r * (1 + dipole), rtol=0, atol=3e-14
    )
    np.testing.assert_allclose(
        result.model_inward.m_as(ACC)[:3],
        9 / r**2 * (1 + 2 * dipole),
        rtol=0,
        atol=3e-14,
    )

    expected_p, expected_g = [], []
    for case, a in zip(result.shells, [3.0, 5.0], strict=True):
        # Independent exterior solid harmonic formula: angular density
        # degree zero and degree-two sectorial, common fixed thickness.
        mass = 4 * pi * a * a * 0.5 * 2500
        assert case.mass.m_as(u.kg) == pytest.approx(mass, rel=3e-15)
        v = 4 * pi * G.magnitude * a * a * 0.5 / r * (2500 + (a / r) ** 2 * rho2 / 5)
        g = (
            4
            * pi
            * G.magnitude
            * a
            * a
            * 0.5
            / r**2
            * (2500 + 3 * (a / r) ** 2 * rho2 / 5)
        )
        expected_p.append(v)
        expected_g.append(g)
        np.testing.assert_allclose(case.potential.m_as(P)[:3], v, rtol=3e-14, atol=0)
        np.testing.assert_allclose(case.inward.m_as(ACC)[:3], g, rtol=3e-14, atol=0)
    assert result.mass_change.m_as(u.kg) == pytest.approx(
        4 * pi * 0.5 * 2500 * (25 - 9), rel=3e-15
    )
    np.testing.assert_allclose(
        result.potential_change.m_as(P)[:3],
        expected_p[1] - expected_p[0],
        rtol=3e-14,
        atol=0,
    )
    np.testing.assert_allclose(
        result.inward_change.m_as(ACC)[:3],
        expected_g[1] - expected_g[0],
        rtol=3e-14,
        atol=0,
    )
    for values in (
        result.density,
        result.model_potential,
        result.model_inward,
        result.potential_change,
        result.inward_change,
        *(s.potential for s in result.shells),
        *(s.inward for s in result.shells),
    ):
        assert np.isnan(values.magnitude[3])


def test_equal_radius_surface_and_signed_density_boundary():
    model, sites, density, _, kw = setup()
    # Equality with the nearest evaluation radius uses exterior limit.
    same = (("A", 6 * u.m), ("B", 6 * u.m))
    out = _shell_reference(model, sites, density, same, **kw)
    assert out.mass_change == 0 * u.kg
    np.testing.assert_array_equal(out.potential_change.magnitude[:3], 0)
    np.testing.assert_array_equal(out.inward_change.magnitude[:3], 0)
    # Mean-zero density contrast has zero total mass, but nonzero
    # higher-degree exterior field. No monopole is invented.
    contrast = Harmonics([0, 0, 0, 0, 0, 0.04], [0, 0, 0, 0, 0, -0.025])
    changed = _shell_reference(
        model, sites, contrast, (("A", 5 * u.m), ("B", 3 * u.m)), **kw
    )
    assert changed.density_mean == 0 * RHO
    assert all(s.mass == 0 * u.kg for s in changed.shells)
    assert (
        changed.mass_change == 0 * u.kg and changed.potential_change.magnitude[0] != 0
    )
    # Explicit zero thickness is a declared zero layer, not missing.
    zero = _shell_reference(
        model, sites, density, same, **(kw | dict(thickness=0 * u.m))
    )
    assert all(s.mass == 0 * u.kg for s in zero.shells)
    np.testing.assert_array_equal(zero.shells[0].potential.magnitude[:3], 0)


def test_incompatible_declarations_and_inner_site():
    model, sites, density, shells, kw = setup()
    for change in (
        dict(density_body="Earth"),
        dict(density_frame="other"),
        dict(normalisation="unnormalized"),
        dict(complete=False),
        dict(tide_system="zero-tide"),
        dict(thickness=-1 * u.m),
        dict(G=-G),
        dict(density_unit=u.m),
        dict(mask=[False] * 3),
        dict(mask=[False] * 4),
        dict(block_size=0),
    ):
        with pytest.raises((ValueError, TypeError)):
            _shell_reference(model, sites, density, shells, **(kw | change))
    for invalid in (
        (("A", 1 * u.m), ("A", 2 * u.m)),
        (("A", 0 * u.m), ("B", 2 * u.m)),
        (("A", 1 * u.m), ("B", 7 * u.m)),
    ):
        with pytest.raises(ValueError):
            _shell_reference(model, sites, density, invalid, **kw)
    with pytest.raises(ValueError):
        _shell_reference(replace(model, frame=None), sites, density, shells, **kw)
    p = sites.points["equator"].position
    uncertain = Position(
        Quantity([6, 0, 0] * u.m, uncertainty=0.1), p.ellipsoid, p.frame, p.epoch
    )
    with pytest.raises(NotImplementedError):
        _shell_reference(
            model,
            FieldSites({"x": Site("x", uncertain)}),
            density,
            shells,
            **(kw | dict(mask=[False])),
        )


def test_close_radii_mass_change_and_order():
    model, sites, density, _, kw = setup()
    a = 3.0
    b = np.nextafter(a, 4.0)
    out = _shell_reference(
        model, sites, density, (("a", a * u.m), ("b", b * u.m)), **kw
    )
    expected = 4 * pi * 2500 * 0.5 * (b - a) * (b + a)
    assert out.mass_change.m_as(u.kg) == pytest.approx(expected, rel=3e-15, abs=0)
    assert out.mass_change.m_as(u.kg) > 0
    reverse = _shell_reference(
        model, sites, density, (("b", b * u.m), ("a", a * u.m)), **kw
    )
    assert reverse.mass_change == -out.mass_change


def test_adjacent_shell_radii_have_a_resolvable_field_difference():
    model, sites, _, _, kw = setup()
    a, b = 3.0, np.nextafter(3.0, 4.0)
    radii = (("a", a * u.m), ("b", b * u.m))
    result = _shell_reference(model, sites, Harmonics([2.5], [0.0]), radii, **kw)
    gm = G.magnitude * 4 * pi * 2500 * 0.5 * (b - a) * (b + a)
    r = sites.radii.nominal.m_as(u.m)[:3]
    np.testing.assert_allclose(
        result.potential_change.m_as(P)[:3], gm / r, rtol=5e-15, atol=0
    )
    np.testing.assert_allclose(
        result.inward_change.m_as(ACC)[:3], gm / r**2, rtol=5e-15, atol=0
    )
