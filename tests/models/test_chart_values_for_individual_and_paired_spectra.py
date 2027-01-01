"""Synthetic controls for chart conventions independently of a live service."""

from dataclasses import replace
from datetime import date

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models import GravityModel
from pygeoid.models._spectrum_chart import SpectrumChart


def _models():
    # Norms per degree: left 1, 2, 5, 12; right 1, 0, 3, 0.
    # Therefore coefficient difference norms 0, 2, 4, 12 (not norm gaps).
    a = GravityModel(
        name="A",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=8 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics(
            [1, 2, 0, 3, 0, 4, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 12],
        ),
    )
    b = replace(
        a,
        name="B",
        coefficients=Harmonics([1, 0, 0, 3, 0, 0, 0, 0, 0, 0], [0] * 10),
    )
    return a, b


def _convention(**kwargs):
    return (
        dict(
            complete=True,
            as_of=date(2008, 9, 26),
            functional="variance",
            degrees=(3, 2, 1),
            individual_excluded=(),
            difference_excluded=(2,),
            signal_basis="raw",
            variance_mode="amplitude",
            cumulative_mode="quadrature",
            decimal_places=3,
        )
        | kwargs
    )


def test_visibility_and_unrounded_cumulative():
    a, b = _models()
    c = SpectrumChart.from_pair(a, b, **_convention())
    assert c.as_of == date(2008, 9, 26)
    assert c.model_names == ("A", "B")
    assert (c.body, c.frame, c.tide_system) == ("Earth", "F", "zero-tide")
    assert c.gm == a.gm and c.expansion_radius == a.radius
    np.testing.assert_array_equal(c.degree, [0, 1, 2, 3])
    np.testing.assert_array_equal(c.individual_displayed, [False, True, True, True])
    np.testing.assert_array_equal(c.difference_displayed, [False, True, False, True])
    np.testing.assert_allclose(c.left.magnitude, [1, 2, 5, 12], rtol=2e-15)
    np.testing.assert_allclose(c.right.magnitude, [1, 0, 3, 0], rtol=2e-15)
    np.testing.assert_allclose(c.difference.magnitude, [0, 2, 4, 12], rtol=2e-15)
    np.testing.assert_allclose(
        c.cumulative.magnitude, [0, 2, 2, np.sqrt(148)], rtol=2e-15
    )
    assert c.cumulative.magnitude[-1] != round(c.cumulative.magnitude[-1], 3)
    printed = SpectrumChart.from_pair(a, b, **_convention(decimal_places=1))
    assert printed.decimal_places == 1
    np.testing.assert_array_equal(printed.cumulative.magnitude, c.cumulative.magnitude)
    additive = SpectrumChart.from_pair(
        a, b, **_convention(cumulative_mode="sum", decimal_places=1)
    )
    assert additive.cumulative.magnitude.tolist() == [0, 2, 2, 14]
    power = SpectrumChart.from_pair(
        a, b, **_convention(variance_mode="power", cumulative_mode="sum")
    )
    np.testing.assert_allclose(power.difference.magnitude, [0, 4, 16, 144], rtol=2e-15)
    np.testing.assert_allclose(power.cumulative.magnitude, [0, 4, 4, 148], rtol=2e-15)
    shown = SpectrumChart.from_pair(a, b, **_convention(difference_excluded=()))
    np.testing.assert_array_equal(shown.difference_power, c.difference_power)
    np.testing.assert_allclose(shown.cumulative.magnitude[-1], np.sqrt(164), rtol=2e-15)

    single = SpectrumChart.from_model(a, **_convention(individual_excluded=(2,)))
    np.testing.assert_array_equal(
        single.individual_displayed, [False, True, False, True]
    )
    assert single.difference is None and single.difference_displayed is None
    np.testing.assert_allclose(
        single.cumulative.magnitude[-1], np.sqrt(148), rtol=2e-15
    )
    np.testing.assert_array_equal(single.left_power, [1, 4, 25, 144])


def test_explicit_reference_and_physical_scaling():
    a, b = _models()
    # GM/r=2; (R/r)^n=2^-n. With normal zonal C20=3, norm
    # of the degree-two residual is 4 for A, 0 for B. gamma=2.
    settings = _convention(
        functional="geoid",
        reference="Synthetic normal reference",
        signal_basis="normal-residual",
        normal_zonals={2: 3},
        evaluation_radius=4 * u.m,
        normal_gravity=2 * u.m / u.s**2,
    )
    c = SpectrumChart.from_pair(a, b, **settings)
    np.testing.assert_allclose(c.left.m_as(u.m), [1, 1, 1, 1.5], rtol=2e-15)
    np.testing.assert_allclose(c.right.m_as(u.m), [1, 0, 0, 0], rtol=2e-15)
    np.testing.assert_allclose(c.difference.m_as(u.m), [0, 1, 1, 1.5], rtol=2e-15)
    alternative = SpectrumChart.from_pair(
        a, b, **(settings | dict(reference="Other reference", normal_zonals={2: 0}))
    )
    assert alternative.left.m_as(u.m)[2] == 1.25
    np.testing.assert_array_equal(
        c.difference.magnitude, alternative.difference.magnitude
    )
    np.testing.assert_array_equal(c.left_power, alternative.left_power)
    assert a.coefficients.cosine[3] == 3
    assert c.normal_zonals == ((2, 3),)
    assert c.individual_displayed[2] and not c.difference_displayed[2]
    gamma = SpectrumChart.from_pair(
        a, b, **(settings | {"normal_gravity": 4 * u.m / u.s**2})
    )
    np.testing.assert_allclose(
        gamma.left.m_as(u.m), c.left.m_as(u.m) / 2, rtol=2e-15, atol=0
    )
    gravity = settings | {"functional": "gravity", "gravity_mode": "radial"}
    radial = SpectrumChart.from_pair(a, b, **gravity)
    # Potential differences [0,2,2,3]; multiply by (n+1)/r.
    np.testing.assert_allclose(
        radial.difference.m_as(u.m / u.s**2), [0, 1, 1.5, 3], rtol=2e-15, atol=0
    )
    anomaly = SpectrumChart.from_pair(
        a, b, **(gravity | {"gravity_mode": "spherical-anomaly"})
    )
    np.testing.assert_allclose(
        anomaly.difference.m_as(u.m / u.s**2), [0, 0, 0.5, 1.5], rtol=2e-15, atol=0
    )
    assert anomaly.individual_displayed[2] and not anomaly.difference_displayed[2]
    same = SpectrumChart.from_pair(a, a, **gravity)
    np.testing.assert_array_equal(same.difference.magnitude, np.zeros(4))


def test_unresolved_and_invalid_settings():
    a, b = _models()
    c = SpectrumChart.from_pair(
        a,
        b,
        **_convention(
            functional="geoid",
            signal_basis="normal-residual",
            individual_excluded=None,
            difference_excluded=None,
            decimal_places=None,
            cumulative_mode=None,
        ),
    )
    assert c.left is c.right is c.difference is c.cumulative is None
    assert c.individual_displayed is c.difference_displayed is None
    assert {
        "reference",
        "normal_zonals",
        "evaluation_radius",
        "normal_gravity",
        "decimal_places",
        "cumulative_mode",
        "individual_excluded",
        "difference_excluded",
    } == set(c.unresolved)
    np.testing.assert_array_equal(c.difference_power, [0, 4, 16, 144])
    d = SpectrumChart.from_pair(
        a, b, **_convention(signal_basis=None, variance_mode="power")
    )
    assert d.left is d.right is None
    np.testing.assert_array_equal(d.difference.magnitude, c.difference_power)
    for kw in (
        {"as_of": None},
        {"functional": "unknown"},
        {"decimal_places": True},
        {"complete": False},
        {"degrees": (4,)},
        {"individual_excluded": (0,)},
        {"evaluation_radius": 1 * u.m},
        {"normal_gravity": -1 * u.m / u.s**2},
        {"normal_zonals": {2: float("nan")}},
        {"cumulative_mode": "unknown"},
    ):
        with pytest.raises((TypeError, ValueError)):
            SpectrumChart.from_pair(a, b, **_convention(**kw))
    with pytest.raises(ValueError, match="aligned"):
        SpectrumChart.from_pair(a, replace(b, frame="G"), **_convention())
    with pytest.raises(ValueError):
        d.degree[0] = 77


def test_recorded_zonal_is_detached_from_source_array():
    a, _ = _models()
    zonal = np.array(3.0)
    options = _convention(
        signal_basis="normal-residual", reference="R", normal_zonals={2: zonal}
    )
    chart = SpectrumChart.from_model(a, **options)
    zonal[()] = 0
    assert chart.normal_zonals == ((2, 3.0),)
    assert chart.left.magnitude[2] == 4.0


def test_geoid_curve_requires_representable_amplitudes_without_cumulative():
    a, _ = _models()
    options = _convention(
        functional="geoid",
        cumulative_mode=None,
        reference="R",
        evaluation_radius=4 * u.m,
        normal_gravity=1e-319 * u.m / u.s**2,
    )
    with pytest.raises(ValueError, match="Unrepresentable"):
        SpectrumChart.from_model(a, **options)
