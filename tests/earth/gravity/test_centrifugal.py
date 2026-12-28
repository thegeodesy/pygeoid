"""Cross-check the centrifugal term of a rotating published model."""

import numpy as np
from thegeodesy import u
from thegeodesy.fields import FieldSites
from thegeodesy.geometry import Ellipsoid, Position, Site
from thegeodesy.gravity import centrifugal
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch

from pygeoid.fields import GravityModel, evaluate_model


def test_centrifugal_components_and_model_rotation():
    e = Ellipsoid("sphere", "test", 1 * u.m, 0)
    t = Epoch(2451545, scale="tt")
    xyz = np.array([[1, 2, 5], [3, 4, 6]])
    sites = FieldSites(
        {str(i): Site("pier", Position(v * u.m, e, "F", t)) for i, v in enumerate(xyz)}
    )
    omega = 2 * u.rad / u.s
    rotation = centrifugal(sites, omega, body="test")
    g = np.array(
        [v.values.nominal.m_as(u.m / u.s**2) for v in rotation.gradient.components]
    ).T
    np.testing.assert_allclose(g, [[4, 8, 0], [12, 16, 0]])
    np.testing.assert_allclose(np.linalg.norm(g, axis=1), 4 * np.sqrt([5, 25]))
    np.testing.assert_allclose(rotation.samples.rows.values.nominal.magnitude, [10, 50])

    model = GravityModel(
        name="test",
        body="test",
        tide_system=None,
        gm=10 * u.m**3 / u.s**2,
        radius=1 * u.m,
        coefficients=Harmonics([1], [0]),
    )
    x, y, z = xyz.T
    coords = (
        np.arctan2(z, np.hypot(x, y)) * u.rad,
        np.arctan2(y, x) * u.rad,
        sites.radii.nominal,
    )
    rotating = evaluate_model(model, *coords, omega=omega).harmonics
    fixed = evaluate_model(model, *coords).harmonics
    np.testing.assert_allclose(
        (rotating.cartesian - fixed.cartesian).magnitude, g, atol=1e-14, rtol=2e-15
    )
    np.testing.assert_allclose(
        (rotating.field.potential - fixed.field.potential).magnitude,
        [10, 50],
        rtol=2e-15,
    )


def test_rotation_in_mixed_units():
    e = Ellipsoid("sphere", "test", 6 * u.km, 0)
    t = Epoch(2451545, scale="tt")
    sites = FieldSites(
        {
            key: Site("pier", Position(v * u.km, e, "F", t))
            for key, v in (("a", [-3, 4, 8]), ("b", [0, 0, -9]))
        }
    )
    field = centrifugal(sites, 1e-4 * u.rad / u.s, body="test")
    np.testing.assert_allclose(
        field.samples.rows.values.nominal.m_as(u.m**2 / u.s**2), [0.125, 0], rtol=1e-15
    )
    np.testing.assert_allclose(
        [v.values.nominal.m_as(u.m / u.s**2) for v in field.gradient.components],
        [[-3e-5, 0], [4e-5, 0], [0, 0]],
        rtol=1e-15,
    )
