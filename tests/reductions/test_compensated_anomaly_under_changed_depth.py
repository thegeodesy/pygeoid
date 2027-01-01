"""Independent closed-shell and nonzonal compensation controls."""

from math import pi, sqrt

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.metrology import Quantity
from thegeodesy.numerics import Harmonics

from pygeoid.reductions._compensation_comparison import _compensation_comparison
from pygeoid.reductions._compensation_layers import _compensation_layers
from pygeoid.reductions._complete_anomaly import _complete_anomaly

G = 6.6743e-11 * u.m**3 / u.kg / u.s**2
MASS = u.kg / u.m**2
ACC = u.m / u.s**2
R = 12 * u.m
KW = dict(radius=R, body="Earth", frame="F", G=G, balance="column")


def test_closed_shell_mass_and_slab():
    density = 3 * u.kg / u.m**3
    h = 1 * u.m
    top = ("top", 10 * u.m, Harmonics([3.0], [0.0]), MASS)
    choices = {}
    for name, depth, d in (("shallow", 8, -2), ("deep", 5, 4)):
        ((identity, radius, height, rho),) = _compensation_layers(
            10 * u.m, h, density, [(name, depth * u.m, d * u.kg / u.m**3, 1.0)]
        )
        mass = (height * rho).m_as(MASS)
        choices[name] = [(identity, radius, Harmonics([mass], [0.0]), MASS)]
        # Negative density and positive thickness, or positive density
        # and negative thickness, both represent the same negative mass.
        assert mass < 0
    # Independent same observed pre-removal anomaly, using existing
    # degree-zero global factor with no shell potential subtracted.
    P = u.m**2 / u.s**2
    obs, _, _ = _complete_anomaly(
        [[-12e-7], [24e-7]] * P, [[0.0], [0.0]] * P, degrees=[0], radius=[12, 12] * u.m
    )
    observed = ObservationVector(("eq", "pole"), Quantity(obs, uncertainty=1e-9))
    result = _compensation_comparison(
        observed,
        [0, 90] * u.deg,
        [30, 120] * u.deg,
        topography=[top],
        choices=choices,
        **KW,
    )
    assert result.observed is observed
    assert result.left.identity == "shallow" and result.right.identity == "deep"
    # A constant closed thin sphere has mass 4πr²σ, exterior
    # potential GM/r and inward attraction GM/r², regardless of depth.
    mass = 4 * pi * 100 * 3
    expected = G.m_as(u.m**3 / u.kg / u.s**2) * mass / 12**2
    assert result.topography[0].mass.m_as(u.kg) == pytest.approx(mass, rel=3e-15)
    np.testing.assert_allclose(
        result.topographic_attraction.values.nominal.m_as(ACC),
        expected,
        atol=2e-23,
        rtol=0,
    )
    for choice in (result.left, result.right):
        assert choice.layers[0].mass.m_as(u.kg) == pytest.approx(-mass, rel=3e-15)
        assert choice.layers[0].potential.cosine[0] < 0
        assert choice.mass_residual.m_as(u.kg) == pytest.approx(0, abs=2e-12, rel=0)
        np.testing.assert_allclose(
            choice.compensation_attraction.values.nominal.m_as(ACC),
            -expected,
            atol=2e-23,
            rtol=0,
        )
        np.testing.assert_allclose(
            choice.total_attraction.values.nominal.m_as(ACC), 0, atol=2e-23, rtol=0
        )
        np.testing.assert_allclose(
            choice.anomaly.values.nominal.m_as(ACC), obs.m_as(ACC), atol=2e-23, rtol=0
        )
    np.testing.assert_allclose(
        result.bouguer.values.nominal.m_as(ACC),
        obs.m_as(ACC) - expected,
        atol=2e-23,
        rtol=0,
    )
    np.testing.assert_allclose(
        result.right_minus_left.values.nominal.m_as(ACC), 0, atol=2e-23, rtol=0
    )
    np.testing.assert_array_equal(
        result.right_minus_left.values.uncertainty.std.m_as(ACC), 0
    )
    # Planar slab attraction is independent of shell radius and observer
    # radius; it does not equal this closed-sphere attraction.
    slab = 2 * pi * G.m_as(u.m**3 / u.kg / u.s**2) * 3
    assert abs(expected - slab) > 1e-10


def nonzonal():
    a = 10.0
    mass = Harmonics([3, 0, 0, 0, 0, 4], [0, 0, 0, 0, 0, -2])
    top = ("top", a * u.m, mass, MASS)
    choices = {}
    for identity, depth in (("left", 8.0), ("right", 5.0)):
        factor = -((a / depth) ** 2)
        choices[identity] = [
            (
                identity,
                depth * u.m,
                Harmonics(mass.cosine * factor, mass.sine * factor),
                MASS,
            )
        ]
    return top, choices


def test_nonzonal_depth_attenuation_and_signed_contrast():
    top, choices = nonzonal()
    observed = ObservationVector(
        ("a", "b", "missing"),
        Quantity([1e-6, -2e-6, 0] * ACC, uncertainty=1e-8),
        [False, False, True],
    )
    result = _compensation_comparison(
        observed,
        [0.0, 0.0, np.nan] * u.rad,
        [0.0, pi / 4, np.nan] * u.rad,
        topography=[top],
        choices=choices,
        **KW,
    )
    assert (
        result.bouguer.mask
        == result.left.anomaly.mask
        == result.right_minus_left.mask
        == observed.mask
    )
    # P22 equatorial = sqrt(15)/2; cosine/sine signed pattern both
    # quadratures at longitudes 0 and pi/4. Inward exterior degree-two
    # contribution = (n+1)*4πG a^(n+2)/(2n+1)r^(n+2) * P22 μ.
    g = G.m_as(u.m**3 / u.kg / u.s**2)
    direction = sqrt(15) / 2 * np.array([4.0, -2.0])
    degree2 = 3 * 4 * pi * g / 5 * (10 / 12) ** 4 * direction
    c0 = 4 * pi * g * (10 / 12) ** 2 * 3
    expected_top = c0 + degree2
    np.testing.assert_allclose(
        result.topographic_attraction.active.values.nominal.m_as(ACC),
        expected_top,
        atol=3e-23,
        rtol=0,
    )
    for choice, ratio in ((result.left, 0.8), (result.right, 0.5)):
        # Equal angular column mass means all a²*surface-mass
        # coefficients cancel; potential attenuates the nonzonal mode.
        expected = degree2 * (1 - ratio**2)
        np.testing.assert_allclose(
            choice.angular_mass_residual.cosine, 0, atol=2e-13, rtol=0
        )
        np.testing.assert_allclose(
            choice.angular_mass_residual.sine, 0, atol=2e-13, rtol=0
        )
        np.testing.assert_allclose(
            choice.compensation_attraction.active.values.nominal.m_as(ACC),
            -c0 - degree2 * ratio**2,
            atol=3e-23,
            rtol=0,
        )
        np.testing.assert_allclose(
            choice.total_attraction.active.values.nominal.m_as(ACC),
            expected,
            atol=3e-23,
            rtol=0,
        )
        np.testing.assert_allclose(
            choice.anomaly.active.values.nominal.m_as(ACC),
            observed.values.nominal.m_as(ACC)[:2] - expected,
            atol=3e-22,
            rtol=0,
        )
        np.testing.assert_allclose(
            choice.anomaly.active.values.uncertainty.std.m_as(ACC),
            1e-8,
            atol=1e-23,
            rtol=0,
        )
    expected_contrast = degree2 * (0.5**2 - 0.8**2)
    np.testing.assert_allclose(
        result.right_minus_left.active.values.nominal.m_as(ACC),
        expected_contrast,
        atol=3e-23,
        rtol=0,
    )
    assert expected_contrast[0] < 0 < expected_contrast[1]
    # Mass-balanced planar columns would both give zero net slab
    # attraction, independent of depth. Spherical nonzonal correction
    # and its depth contrast are strictly nonzero.
    assert np.all(abs(expected_contrast) > 1e-10)
    np.testing.assert_array_equal(
        result.right_minus_left.active.values.uncertainty.std.m_as(ACC), 0
    )


def test_balance_policy_and_invalid_layers():
    top, choices = nonzonal()
    observed = ObservationVector(("p",), Quantity.exact([1e-6] * ACC))
    left = choices["left"][0]
    # Remove only the compensated nonzonal mode. Global mass balance
    # still holds; full angular-column balance now fails.
    redistributed = (
        left[0],
        left[1],
        Harmonics([left[2].cosine[0], 0, 0, 0, 0, 0], [0] * 6),
        left[3],
    )
    changed = choices | {"left": [redistributed]}
    with pytest.raises(ValueError, match="mass balance"):
        _compensation_comparison(
            observed, [0] * u.deg, [0] * u.deg, topography=[top], choices=changed, **KW
        )
    allowed = _compensation_comparison(
        observed,
        [0] * u.deg,
        [0] * u.deg,
        topography=[top],
        choices=changed,
        **(KW | {"balance": "global"}),
    )
    assert allowed.left.mass_residual.m_as(u.kg) == pytest.approx(0, abs=2e-12)
    assert allowed.left.angular_mass_residual.cosine[-1] != 0
    for change in (
        {"left": [("top", left[1], left[2], left[3])]},
        {"left": [(left[0], 11 * u.m, left[2], left[3])]},
        {"left": [(left[0], left[1], Harmonics([0], [0]), left[3])]},
        {"left": [(left[0], left[1], left[2], u.m)]},
        {"left": []},
    ):
        with pytest.raises((TypeError, ValueError)):
            _compensation_comparison(
                observed,
                [0] * u.deg,
                [0] * u.deg,
                topography=[top],
                choices=choices | change,
                **KW,
            )
    with pytest.raises(ValueError):
        _compensation_comparison(
            observed,
            [0] * u.deg,
            [0] * u.deg,
            topography=[top],
            choices=choices,
            **(KW | {"radius": 9 * u.m}),
        )
