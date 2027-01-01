"""Analytic monopole and signed responses, independent of a field service."""

from dataclasses import replace

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.fields import FieldSites
from thegeodesy.geometry import Ellipsoid, Position, Site, paired_sites
from thegeodesy.gravity import LevelEllipsoid
from thegeodesy.metrology import Quantity
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch

from pygeoid.models import GlobalGravityModel, GravityReference

EPOCH = Epoch(2451545, scale="tt")
SPHERE = Ellipsoid("Sphere", "Earth", 2 * u.m, 0)
GM = 4 * u.m**3 / u.s**2
ACC = u.m / u.s**2
POT = u.m**2 / u.s**2


def evaluate(*, omega=None, sites=None):
    model = GlobalGravityModel(
        name="monopole",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=GM,
        radius=2 * u.m,
        coefficients=Harmonics([1], [0]),
    )
    if sites is None:
        points = paired_sites(
            ["a", "b", "c", "d"],
            [0, 90, 35, 0] * u.deg,
            [30] * 4 * u.deg,
            [0, 0, 1, 2] * u.m,
            ellipsoid=SPHERE,
            frame="F",
            epoch=EPOCH,
        )
        sites = FieldSites(
            dict(zip(("eq", "pole", "tilt", "high"), points, strict=True))
        )
    return model.evaluate_sites(
        sites,
        omega=omega,
        tide_system="zero-tide",
        mask=[False, True, False, False],
        pole_longitudes={"pole": 30 * u.deg},
    )


def values(row, unit, result):
    assert row.ids == result.ids and row.mask == result.mask
    assert row.values.nominal.units == unit
    return row.values.nominal.m_as(unit)


@pytest.mark.parametrize("w", [None, 0.25, 0.5])
def test_rotating_monopole_and_norms(w):
    result = evaluate(omega=None if w is None else w * u.rad / u.s)
    # r is positional radius (not expansion radius or height).
    r = np.array([2, 2, 3, 4])
    phi = np.deg2rad([0, 90, 35, 0])
    spin2 = 0 if w is None else w**2
    c = np.cos(phi)
    inward = 4 / r**2
    expected_g = np.hypot(spin2 * r * c * np.sin(phi), inward - spin2 * r * c**2)
    expected_W = 4 / r + spin2 * (r * c) ** 2 / 2
    # These absolute SI tolerances allow a few dozen binary64 roundoff
    # operations on O(1) controls, including two coordinate conversions.
    np.testing.assert_allclose(
        values(result.gravitational_potential, POT, result), 4 / r, atol=2e-14, rtol=0
    )
    np.testing.assert_allclose(
        values(result.gravity_potential(), POT, result), expected_W, atol=2e-14, rtol=0
    )
    np.testing.assert_allclose(
        values(result.gravitation(), ACC, result), inward, atol=2e-14, rtol=0
    )
    np.testing.assert_allclose(
        values(result.gravity(), ACC, result), expected_g, atol=2e-14, rtol=0
    )
    if w == 0.5:
        # At the high equator the combined gravity is outward, but its
        # norm is positive (not the signed downward acceleration).
        assert result.total_acceleration.components[2].values.nominal.magnitude[-1] < 0
        assert result.gravity().values.nominal.magnitude[-1] > 0
    assert len(result) == 7 + 1  # unchanged NamedTuple layout


def test_normal_field_height_and_reference():
    result = evaluate(omega=0.5 * u.rad / u.s)
    # Normal sphere is nonrotating, with a GM distinct from the actual field.
    field = LevelEllipsoid(SPHERE, 8 * u.m**3 / u.s**2, 0 * u.rad / u.s)
    r = np.array([2, 2, 3, 4])
    expected = 8 / r**2
    np.testing.assert_allclose(
        values(result.ellipsoidal_height(), u.m, result), r - 2, atol=2e-14, rtol=0
    )
    np.testing.assert_array_equal(
        values(result.ellipsoidal_height(at_zero=True), u.m, result), 0
    )
    np.testing.assert_allclose(
        values(result.normal_gravity(reference=field), ACC, result),
        expected,
        atol=2e-14,
        rtol=0,
    )
    np.testing.assert_allclose(
        values(result.normal_gravity(reference=field, at_zero=True), ACC, result),
        2,
        atol=2e-14,
        rtol=0,
    )
    ref = GravityReference(
        field,
        radius=3 * u.m,
        u0=field.surface_potential,
        epoch=EPOCH,
        tide_system="zero-tide",
        datum="test",
        provenance="synthetic",
    )
    np.testing.assert_allclose(
        result.normal_gravity(reference=ref).values.nominal.magnitude,
        expected,
        atol=2e-14,
        rtol=0,
    )
    with pytest.raises(ValueError, match="epoch or tide"):
        result.normal_gravity(
            reference=GravityReference(
                field,
                radius=3 * u.m,
                u0=field.surface_potential,
                epoch=Epoch(2451546, scale="tt"),
                tide_system="zero-tide",
                datum="test",
                provenance="synthetic",
            )
        )
    other = LevelEllipsoid(Ellipsoid("other", "Earth", 3 * u.m, 0), GM, 0 * u.rad / u.s)
    with pytest.raises(ValueError, match="ellipsoid"):
        result.normal_gravity(reference=other)
    with pytest.raises(TypeError):
        result.normal_gravity(reference=None)
    with pytest.raises(ValueError):
        result.normal_gravity(reference=field, at_zero=1)


def test_shared_responses_on_equator_and_zero_norm():
    old = evaluate().sites
    pos = Position(
        Quantity([2, 0, 0] * u.m, uncertainty=[0.1, 0, 0]), SPHERE, "F", EPOCH
    )
    sites = FieldSites(dict(old.points) | {"eq": Site("a", pos)})
    spin = Quantity(0.5 * u.rad / u.s, uncertainty=0.02)
    result = evaluate(omega=spin, sites=sites)
    # At r=2: W=GM/r+w²r²/2, dW/dr=-1+0.5=-0.5, dW/dw=2.
    assert result.gravity_potential().values[0].uncertainty.std.m_as(
        POT
    ) == pytest.approx(np.hypot(0.05, 0.04), abs=2e-14, rel=0)
    # g=GM/r²-w²r, dg/dr=-1.25, dg/dw=-2.
    assert result.gravity().values[0].uncertainty.std.m_as(ACC) == pytest.approx(
        np.hypot(0.125, 0.04), abs=2e-14, rel=0
    )
    field = LevelEllipsoid(SPHERE, GM, 0 * u.rad / u.s)
    assert result.normal_gravity(reference=field).values[0].uncertainty.std.m_as(
        ACC
    ) == pytest.approx(0.1, abs=2e-14, rel=0)
    assert (
        result.normal_gravity(reference=field, at_zero=True)
        .values[0]
        .uncertainty.std.m_as(ACC)
        == 0
    )
    # At r=2, w=sqrt(GM/r³) the cancellation is near zero. For exact
    # binary cancellation choose r=1, GM=4 and w=2 instead.
    exact = Position([1, 0, 0] * u.m, SPHERE, "F", EPOCH)
    at_one = FieldSites(dict(old.points) | {"eq": Site("a", exact)})
    zero = evaluate(omega=2 * u.rad / u.s, sites=at_one)
    assert zero.gravity().values.nominal.magnitude[0] == 0
    uncertain = replace(exact, xyz=Quantity([1, 0, 0] * u.m, uncertainty=[0.1, 0, 0]))
    uncertain_sites = FieldSites(dict(old.points) | {"eq": Site("a", uncertain)})
    with pytest.raises(ValueError, match="zero acceleration"):
        evaluate(omega=2 * u.rad / u.s, sites=uncertain_sites).gravity()
