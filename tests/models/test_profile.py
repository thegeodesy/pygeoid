"""Verify profile geometry separately from the finite gravity series."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid, GeodesicPath
from thegeodesy.metrology import Quantity
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch

from pygeoid.models import GravityModel, gravity_profile

EPOCH = Epoch(2451545, scale="tt")
SURFACE = Ellipsoid("sphere", "Earth", 6400 * u.km, 0)
PATH = GeodesicPath([0, 0, 60] * u.deg, [0, 90, 90] * u.deg, ellipsoid=SURFACE)
MODEL = GravityModel(
    name="test",
    body="Earth",
    frame="F",
    gm=4.096e14 * u.m**3 / u.s**2,
    radius=6400 * u.km,
    tide_system=None,
    coefficients=Harmonics([1], [0]),
)


def test_paired_profile_on_two_legs_and_repeated_distances():
    # The additional sine coefficient gives V1 = GM a y/r^3.
    # Thus -dV/dr = GM/r^2 (1 + 2 a y/r^2).
    model = replace(MODEL, coefficients=Harmonics([1, 0, 0], [0, 0, 1 / np.sqrt(3)]))
    distance = np.array([120, 0, 30, 120]) * np.pi / 180 * 6400 * u.km
    height = np.array([0, 100, 50, 200])
    ids = ("station", "start", "east", "repeat")
    result = gravity_profile(
        model,
        PATH,
        distance,
        height=height * u.m,
        frame="F",
        epoch=EPOCH,
        ids=ids,
        block_size=2,
    )

    assert result.sites.ids == ids == result.harmonics.inward.ids
    assert result.sites.epochs == (EPOCH,) * 4
    assert result.model is model and result.omega is None
    assert_allclose(
        result.samples.latitude.m_as(u.deg), [30, 0, 0, 30], rtol=0, atol=1e-13
    )
    assert_allclose(
        result.samples.longitude.m_as(u.deg), [90, 0, 30, 90], rtol=0, atol=1e-13
    )
    r = 6400000 + height
    factor = np.array([np.sqrt(3) / 2, 0, 0.5, np.sqrt(3) / 2])
    expected = 4.096e14 / r**2 * (1 + 2 * 6400000 * factor / r)
    assert_allclose(
        result.harmonics.inward.values.nominal.m_as(u.m / u.s**2), expected, rtol=4e-15
    )


def test_rotating_monopole_and_common_height_response():
    height = Quantity(0 * u.m, uncertainty=2)
    rate = 1e-4 * u.rad / u.s
    result = gravity_profile(
        MODEL,
        PATH,
        [0, 2000] * u.km,
        height=height,
        frame="F",
        epoch=EPOCH,
        omega=rate,
    )
    rate[...] = 2e-4 * u.rad / u.s
    assert result.omega.m_as(u.rad / u.s) == 1e-4

    # On the equator g = GM/r² - omega² r. Relative tolerances cover
    # rounding in the rotations, synthesis and covariance products.
    g = result.harmonics.magnitude.values
    assert_allclose(g.nominal.m_as(u.m / u.s**2), 10 - 0.064, rtol=4e-15)
    dg = -20 / 6400000 - 1e-8
    assert_allclose(g.covariance(height).m_as(u.m**2 / u.s**2), 4 * dg, rtol=8e-15)
    assert_allclose(g.covariance(g).m_as(u.m**2 / u.s**4), 4 * dg**2, rtol=1e-14)


def test_ellipsoidal_height_follows_normal_instead_of_radius():
    surface = Ellipsoid("oblate", "Earth", 6400 * u.km, 0.01)
    route = GeodesicPath([45, 50] * u.deg, [0, 0] * u.deg, ellipsoid=surface)
    result = gravity_profile(
        MODEL, route, [0] * u.m, height=2 * u.km, frame="F", epoch=EPOCH
    )
    normal = np.array([1, 0, 1]) / np.sqrt(2)
    v = np.square([6400000.0, 6400000.0, 6336000.0]) * normal
    xyz = v / np.sqrt(normal @ v) + 2000 * normal
    assert_allclose(result.sites.xyz.nominal.m_as(u.m), xyz, atol=3e-9, rtol=0)
    assert_allclose(
        result.harmonics.magnitude.values.nominal.m_as(u.m / u.s**2),
        4.096e14 / (xyz @ xyz),
        rtol=4e-15,
    )


def test_profile_inputs_are_explicit_and_paired():
    args = dict(
        height=0 * u.m,
        frame="F",
        epoch=EPOCH,
        distance=[0, 1] * u.km,
        model=MODEL,
        path=PATH,
    )
    for bad in (
        dict(frame="other"),
        dict(model=replace(MODEL, body="Moon")),
        dict(ids=("x", "x")),
        dict(height=[1] * u.m),
        dict(distance=1 * u.m),
        dict(distance=Quantity([1, 2] * u.km)),
        dict(distance=[[0, 1]] * u.km),
        dict(distance=[-1, 0] * u.m),
    ):
        with pytest.raises((TypeError, ValueError)):
            gravity_profile(**(args | bad))
