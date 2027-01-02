from math import pi, sqrt

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.estimation._compensation_depth_modes import _compensation_depth_modes

MASS = u.kg / u.m**2
G = 6.67430e-11  # m³/(kg s²)
N = np.array([0, 1, 1, 2, 2, 2])
SIGMA_C = np.array([-3.0, 2.0, 0.0, 4.0, 0.0, -2.0])
SIGMA_S = np.array([0.0, 0.0, 1.0, 0.0, -3.0, 2.0])


def _potential(a, r, c, s):
    # Independent physical shell potential: sigma times surface area
    # and spherical attenuation, with the normalised degree factor.
    weight = 4 * pi * G * a * a / (r * (2 * N + 1)) * (a / r) ** N
    return Harmonics(c * weight, s * weight)


def test_fixed_angular_mass_and_symmetric_depth_response():
    a, r = 6.0, 10.0
    nominal = _potential(a, r, SIGMA_C, SIGMA_S)
    layer = ("root", a * u.m, r * u.m, MASS, nominal)
    result = _compensation_depth_modes(
        layer,
        depth_modes={
            "common depth": 0.2 * u.m,
            "upslope": -10 * u.cm,
            "fixed": 0 * u.m,
        },
    )
    assert result.layer == layer and result.layer[-1] is nominal
    assert tuple(result.potential_responses) == ("common depth", "upslope", "fixed")
    # Hold the whole angular mass pattern a² sigma, r, G and angles fixed.
    # Moving inward by delta means a' = a - delta, sigma'=sigma*(a/a')².
    for source, dd in (("common depth", 0.2), ("upslope", -0.1), ("fixed", 0.0)):
        physical = result.potential_responses[source]
        radial = result.inward_responses[source]
        for name in ("cosine", "sine"):
            expected = -N * dd / a * getattr(nominal, name)
            np.testing.assert_allclose(
                getattr(physical, name), expected, rtol=3e-15, atol=0
            )
            np.testing.assert_allclose(
                getattr(radial, name), expected * (N + 1) / r, rtol=3e-15, atol=0
            )
            assert getattr(physical, name)[0] == getattr(radial, name)[0] == 0
        assert result.mass_responses[source].m_as(u.kg) == 0
        if not dd:
            continue
        # For degree <=2 the central difference of the mass-conserving
        # power is exact analytically; 1e-4 source step limits round-off
        # amplification. Check both independent quadratures.
        h = 1e-4

        def shifted(step):
            b = a - step * dd
            return _potential(b, r, SIGMA_C * (a / b) ** 2, SIGMA_S * (a / b) ** 2)

        plus, minus = shifted(h), shifted(-h)
        for name in ("cosine", "sine"):
            numeric = (getattr(plus, name) - getattr(minus, name)) / (2 * h)
            np.testing.assert_allclose(
                getattr(physical, name), numeric, rtol=2e-9, atol=2e-20
            )
            np.testing.assert_allclose(
                getattr(radial, name), numeric * (N + 1) / r, rtol=2e-9, atol=2e-20
            )
    np.testing.assert_allclose(
        result.inward.cosine, nominal.cosine * (N + 1) / r, rtol=2e-15, atol=0
    )
    # At equator and longitude pi/4, P22=sqrt(15)/2 and S22 contributes;
    # sign of C00 does not influence the response. The S22 direction is
    # nonzero even though its matching cosine phase vanishes there.
    s22 = result.inward_responses["common depth"].sine[-1] * sqrt(15) / 2
    expected_s22 = -2 * 0.2 / a * (3 / r) * nominal.sine[-1] * sqrt(15) / 2
    assert s22 == pytest.approx(expected_s22, rel=3e-15, abs=0)


def test_degree_zero_only_and_exterior_boundary():
    p = Harmonics([-1.0], [0.0])
    result = _compensation_depth_modes(
        ("root", 2 * u.m, 3 * u.m, MASS, p), depth_modes={"shared": 1 * u.m}
    )
    assert result.inward.cosine[0] == pytest.approx(-1 / 3, rel=2e-15)
    assert result.potential_responses["shared"].cosine[0] == 0
    assert result.inward_responses["shared"].cosine[0] == 0
    assert result.mass_responses["shared"] == 0 * u.kg
    with pytest.raises(ValueError, match="tangent"):
        _compensation_depth_modes(
            ("root", 2 * u.m, 2 * u.m, MASS, p), depth_modes={"shared": 1 * u.m}
        )
    boundary = _compensation_depth_modes(
        ("root", 2 * u.m, 2 * u.m, MASS, p), depth_modes={"fixed": 0 * u.m}
    )
    assert boundary.inward.cosine[0] == -0.5
    assert boundary.inward_responses["fixed"].cosine[0] == 0


def test_invalid_support_and_modes():
    p = Harmonics([1, 0, 1], [0, 0, 0])
    layer = ("root", 1 * u.m, 2 * u.m, MASS, p)
    for invalid in (
        ("root", 0 * u.m, 2 * u.m, MASS, p),
        ("root", 3 * u.m, 2 * u.m, MASS, p),
        ("root", 1 * u.m, 2 * u.m, u.kg / u.m**3, p),
        (" ", 1 * u.m, 2 * u.m, MASS, p),
        ("root", [1] * u.m, 2 * u.m, MASS, p),
        layer[:4],
    ):
        with pytest.raises((ValueError, TypeError)):
            _compensation_depth_modes(invalid, depth_modes={"d": 1 * u.m})
    for modes in (
        {},
        {" ": 1 * u.m},
        {"d ": 1 * u.m},
        {"d": np.nan * u.m},
        {"d": [1] * u.m},
        {"d": 1 * u.s},
    ):
        with pytest.raises((ValueError, TypeError)):
            _compensation_depth_modes(layer, depth_modes=modes)
