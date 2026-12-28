"""Independent magnitude, incidence, mean and covariance controls."""

from dataclasses import replace

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.fields import FieldSites
from thegeodesy.geometry import Ellipsoid, Position, Site
from thegeodesy.metrology import Quantity
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch, Interval

from pygeoid.models import (
    GravityModel,
    GravityObservations,
    GravityRow,
    compare_gravity,
)

R = 6400000.0
GM = 4.096e14 * u.m**3 / u.s**2
SPHERE = Ellipsoid("sphere", "Earth", R * u.m, 0)
T = Epoch(2451545, scale="tt")
MONO = Harmonics([1], [0])
MODEL = GravityModel(
    name="test",
    body="Earth",
    gm=GM,
    radius=R * u.m,
    frame="F",
    tide_system="zero-tide",
    coefficients=MONO,
)
OPTIONS = dict(omega=0 * u.rad / u.s, correction_basis="static")


def data(values=None, offset=None):
    x = Quantity.exact([R, 0, 0] * u.m)
    if offset is not None:
        x = x + offset * np.array([1, 0, 0])
    points = FieldSites(
        {
            "z": Site("far", Position([0, 0, 2 * R] * u.m, SPHERE, "F", T)),
            "x": Site("near", Position(x, SPHERE, "F", T + Interval(1))),
        }
    )
    rows = {
        "level": GravityRow("mean", ("z", "x"), (0.75, 0.25), ("a", "b")),
        "tie": GravityRow("difference", ("x", "z"), (-1, 1), ("a", "b")),
        "station": GravityRow("absolute", ("x",), (1,), ("a",)),
    }
    if values is None:
        values = Quantity([1e9 + 2, -7.5e8 - 1, 4.375e8 + 3] * u.uGal, uncertainty=1)
    obs = ObservationVector(["station", "tie", "level"], values)
    return GravityObservations(
        points, obs, rows, "zero tide", "static", observable="gravity-magnitude"
    )


def test_site_and_observation_order():
    survey = data()
    result = compare_gravity(survey, MODEL, block_size=1, **OPTIONS)
    assert result.harmonics.field.samples.sites is survey.sites
    assert result.harmonics.field.gradient.frame == survey.sites.frame
    assert result.harmonics.magnitude.ids == result.samples.ids == ("z", "x")
    assert result.prediction.ids == result.residuals.ids == ("station", "tie", "level")
    assert result.data.sites.epochs == (T, T + Interval(1))
    assert result.data.rows["tie"].parents == ("a", "b")
    np.testing.assert_allclose(
        result.samples.values.nominal.m_as(u.uGal), [2.5e8, 1e9], rtol=2e-15
    )
    np.testing.assert_allclose(
        result.prediction.values.nominal.m_as(u.uGal),
        [1e9, -7.5e8, 4.375e8],
        rtol=2e-15,
    )
    # Allow two ulps when subtracting the billion-microgal background.
    np.testing.assert_allclose(
        result.residuals.values.nominal.m_as(u.uGal), [2, -1, 3], atol=3e-7, rtol=0
    )


def test_transverse_attraction_and_rotation_are_included():
    # V=GM/r(1+R*y/(10r²)). Both sites have a transverse component
    # along y. The far site lies on the rotation axis.
    model = replace(MODEL, coefficients=Harmonics([1, 0, 0], [0, 0, 0.1 / np.sqrt(3)]))
    result = compare_gravity(
        data(), model, omega=1e-4 * u.rad / u.s, correction_basis="static"
    )
    g = np.array([np.hypot(2.5, 0.125), np.hypot(10 - 1e-8 * R, 1.0)])
    np.testing.assert_allclose(
        result.samples.values.nominal.m_as(u.m / u.s**2), g, rtol=2e-15
    )
    np.testing.assert_allclose(
        result.prediction.values.nominal.m_as(u.m / u.s**2),
        [g[1], g[0] - g[1], 0.75 * g[0] + 0.25 * g[1]],
        rtol=2e-15,
    )


def test_common_model_and_position_responses():
    radius = Quantity(0 * u.m, uncertainty=0.001)
    gm = Quantity(GM, uncertainty=1e-9 * GM)
    mode = Quantity(0.0, uncertainty=2e-9)
    result = compare_gravity(
        data(offset=radius), MODEL, gm=gm, coefficient_modes=[(MONO, mode)], **OPTIONS
    )
    # A fractional error of 1e-9 adds one microgal at x, a quarter at z.
    # A 1 mm increase at x subtracts 2 g dr/r.
    mass = np.array([1, -0.75, 0.4375])
    dr = -2e6 / R * np.array([1, -1, 0.25])
    expected = 5 * np.outer(mass, mass) + np.outer(dr, dr)
    q = result.prediction.values
    np.testing.assert_allclose(q.covariance(q).m_as(u.uGal**2), expected, rtol=8e-15)
    residual = result.residuals.values
    np.testing.assert_allclose(
        residual.covariance(residual).m_as(u.uGal**2), expected + np.eye(3), rtol=8e-15
    )
    np.testing.assert_allclose(
        residual.covariance(radius).m_as(u.uGal * u.m), -dr * 0.001, rtol=8e-15
    )


def test_measurements_share_an_unresolved_model_scale():
    scale = Quantity(0.0, name="scale")
    response = scale * (np.array([1e9, -7.5e8, 4.375e8]) * u.uGal)
    observations = data().observations.values + response
    result = compare_gravity(
        data(observations), MODEL, coefficient_modes=[(MONO, scale)], **OPTIONS
    )

    assert result.prediction.values.uncertainty.missing == ("scale",)
    assert not result.residuals.values.uncertainty.missing
    np.testing.assert_allclose(result.residuals.values.uncertainty.std.m_as(u.uGal), 1)


def test_published_sigmas_are_not_independent_modes():
    model = replace(MODEL, errors={"formal": Harmonics([1e-9], [0])})
    result = compare_gravity(data(), model, **OPTIONS)
    assert not result.prediction.values.responses
    assert result.model.errors["formal"].cosine[0] == 1e-9


@pytest.mark.parametrize(
    "change",
    [
        dict(frame=None),
        dict(frame="other"),
        dict(body="Mars"),
        dict(tide_system=None),
        dict(tide_system="tide-free"),
        dict(coefficients=Harmonics([0], [0])),
        dict(coefficients=Harmonics([-1], [0])),
        dict(coefficients=Harmonics([0, 0, 1], [0, 0, 0]), first_degree=1),
    ],
)
def test_incompatible_models(change):
    with pytest.raises(ValueError):
        compare_gravity(data(), replace(MODEL, **change), **OPTIONS)


def test_required_declarations():
    survey = data()
    with pytest.raises(ValueError, match="observable"):
        compare_gravity(replace(survey, observable=None), MODEL, **OPTIONS)
    with pytest.raises(ValueError, match="observable"):
        compare_gravity(
            replace(survey, observable="inward-radial-gravity"), MODEL, **OPTIONS
        )
    with pytest.raises(ValueError, match="magnitude"):
        replace(survey, observable="inward")
    for change in [
        dict(omega=None),
        dict(correction_basis="other"),
        dict(gm=Quantity(GM + 1 * u.m**3 / u.s**2, uncertainty=1)),
    ]:
        with pytest.raises(ValueError):
            compare_gravity(survey, MODEL, **(OPTIONS | change))


def test_shared_errors_against_off_axis_cartesian_difference():
    # One scalar source changes both positions, the mass and a dipole.
    scale = Quantity(0.0, uncertainty=1)
    p = R * np.array([[0.0, 1.2, -1.6], [0.8, 0.0, 0.6]])
    dp = np.array([[340.0, -25.0, 180.0], [-420.0, 132.0, 74.0]])
    survey = data()
    sites = FieldSites(
        {
            k: Site(
                k, Position(Quantity.exact(a * u.m) + scale * (b * u.m), SPHERE, "F", T)
            )
            for k, a, b in zip(survey.sites.ids, p, dp, strict=True)
        }
    )
    survey = replace(survey, sites=sites)
    model = replace(MODEL, coefficients=Harmonics([1, 0, 0], [0, 0, 0.1 / np.sqrt(3)]))
    mode = Harmonics([0, 0, 0], [0, 0, 1e-4 / np.sqrt(3)])
    result = compare_gravity(
        survey,
        model,
        omega=1e-4 * u.rad / u.s,
        correction_basis="static",
        gm=(1 + scale * 2e-4) * GM,
        coefficient_modes=[(mode, scale)],
    )

    def residual_change(t):
        xyz = p + dp * t
        r = np.linalg.norm(xyz, axis=1)[:, None]
        gm = 4.096e14 * (1 + 2e-4 * t)
        dipole = R * (0.1 + 1e-4 * t)
        a = gm / r**3 * (-xyz + dipole * ([0, 1, 0] - 3 * xyz[:, 1:2] * xyz / r**2))
        a[:, :2] += 1e-8 * xyz[:, :2]
        far, near = np.linalg.norm(a, axis=1)
        return -np.array([near, far - near, 0.75 * far + 0.25 * near])

    # Perturb the field by order 1e-6 to resolve the slope in binary64.
    step = 0.01
    expected = (residual_change(step) - residual_change(-step)) / (2 * step)
    actual = result.residuals.values.covariance(scale).m_as(u.m / u.s**2)
    np.testing.assert_allclose(actual, expected, rtol=2e-8, atol=2e-13)


def test_repeated_samples_cancel_unknown_model_error():
    survey = data()
    site = survey.sites.points["x"]
    sites = FieldSites({"z": site, "x": site})
    shared = Quantity(0.0, name="scale")
    result = compare_gravity(
        replace(survey, sites=sites),
        MODEL,
        coefficient_modes=[(MONO, shared)],
        **OPTIONS,
    )
    q = result.prediction.values
    assert q[1].nominal.magnitude == 0
    assert not q[1].uncertainty.missing
    assert q[0].uncertainty.missing == q[2].uncertainty.missing == ("scale",)
    assert not (q[0] - q[2]).uncertainty.missing
