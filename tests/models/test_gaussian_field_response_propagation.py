import numpy as np
import pytest
from scipy.special import eval_legendre
from thegeodesy import u
from thegeodesy.numerics import Harmonics, harmonic_index, harmonic_size

from pygeoid.models import GravityModel, evaluate_model
from pygeoid.models._gaussian_filter import _gaussian_field_responses


def _model(h, **kwargs):
    return GravityModel(
        name="impulse",
        body="synthetic",
        frame="F",
        tide_system="zero-tide",
        gm=1 * u.m**3 / u.s**2,
        radius=1 * u.m,
        coefficients=h,
        **kwargs,
    )


def test_realised_impulse_and_signed_modes():
    n = np.arange(33)
    p = harmonic_size(int(n[-1]))
    c = np.zeros(p)
    z = np.zeros(p)
    c[[harmonic_index(int(k), 0) for k in n]] = np.sqrt(2 * n + 1) / (4 * np.pi)
    h = Harmonics(c, z)
    mode_c = -c.copy()
    mode_s = z.copy()
    mode_s[harmonic_index(2, 1)] = -5
    mode = Harmonics(mode_c, mode_s)
    m = _model(
        h, errors={"formal": Harmonics(2 * c, z), "calibrated": Harmonics(3 * c, z)}
    )
    kw = dict(
        modes={"shared": mode},
        definition="6sigma",
        radius=None,
        complete=True,
        identity="declared",
        previous=(),
    )
    sigma = 0.15
    r = _gaussian_field_responses(m, length=6 * sigma * u.rad, **kw)
    assert r.original is m and r.history == ("declared",) and r.definition == "6sigma"
    assert (
        r.length == 6 * sigma * u.rad
        and r.radius is None
        and r.sigma.m_as(u.rad) == pytest.approx(sigma)
    )
    expected = np.exp(-0.5 * (sigma * n) ** 2)
    np.testing.assert_allclose(r.weights, expected, rtol=2e-14, atol=0)
    packed = np.repeat(expected, n + 1)
    np.testing.assert_allclose(
        r.modes["shared"].cosine, mode_c * packed, rtol=2e-14, atol=0
    )
    np.testing.assert_allclose(
        r.modes["shared"].sine, mode_s * packed, rtol=2e-14, atol=0
    )
    np.testing.assert_allclose(
        r.filtered.errors["formal"].cosine, 2 * c * packed, rtol=2e-14, atol=0
    )
    np.testing.assert_allclose(
        r.filtered.errors["calibrated"].cosine, 3 * c * packed, rtol=2e-14, atol=0
    )
    np.testing.assert_array_equal(m.coefficients.cosine, c)
    # A north-pole impulse has finite-band kernel sum (2n+1) T_n P_n / (4pi).
    # Evaluate the actual filtered harmonic model against an independent
    # direct Legendre sum, not a planar Gaussian bell.
    theta = np.deg2rad([0, 5, 15, 45, 90, 180])
    control = np.array(
        [
            np.sum((2 * n + 1) * expected * eval_legendre(n, np.cos(x))) / (4 * np.pi)
            for x in theta
        ]
    )
    y = evaluate_model(
        r.filtered, (np.pi / 2 - theta) * u.rad, 0 * u.deg, 1 * u.m
    ).harmonics.field.potential.m_as(u.m**2 / u.s**2)
    np.testing.assert_allclose(y, control, atol=3e-13, rtol=0)
    zero = _gaussian_field_responses(m, length=0 * u.deg, **kw)
    np.testing.assert_array_equal(zero.weights, np.ones_like(n))
    np.testing.assert_array_equal(zero.filtered.coefficients.cosine, c)
    np.testing.assert_array_equal(zero.modes["shared"].sine, mode_s)
    with pytest.raises(ValueError, match="unfiltered"):
        _gaussian_field_responses(
            r.filtered,
            length=6 * sigma * u.rad,
            **(kw | {"previous": r.history, "modes": r.modes}),
        )
    for changes in (
        {"radius": 1 * u.m},
        {"definition": "implicit"},
        {"complete": False},
        {"modes": {"wrong": Harmonics([1], [0])}},
    ):
        with pytest.raises(ValueError):
            _gaussian_field_responses(m, length=6 * sigma * u.rad, **(kw | changes))


def test_high_degree_halftransfer():
    degree = 2190
    c = np.zeros(harmonic_size(degree))
    s = np.zeros_like(c)
    c[-1] = 2
    s[-1] = -4
    h = Harmonics(c, s)
    m = _model(h, first_degree=degree)
    radius = 10 * u.km
    length = (2 * np.pi / degree) * radius
    r = _gaussian_field_responses(
        m,
        modes={"signed": h},
        length=length,
        definition="halftransfer",
        radius=radius,
        complete=True,
        identity="high",
        previous=(),
    )
    np.testing.assert_array_equal(r.degrees, [degree])
    np.testing.assert_allclose(r.weights, [0.5], rtol=2e-15, atol=0)
    assert (
        r.filtered.degree == r.original.degree == degree
        and r.filtered.first_degree == degree
    )
    assert r.radius == radius and r.length == length
    np.testing.assert_allclose(
        [r.filtered.coefficients.cosine[-1], r.modes["signed"].sine[-1]],
        [1, -2],
        rtol=2e-15,
        atol=0,
    )
    assert np.count_nonzero(r.filtered.coefficients.cosine) == 1
