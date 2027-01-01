import numpy as np
import pytest
from thegeodesy import u

from pygeoid.models._geoid_samples import _shifted_geoid_samples

P = u.m**2 / u.s**2
G = 6.6743e-11 * u.m**3 / u.kg / u.s**2


def test_two_pass_monopole():
    ids = ("positive", "negative", "terrain-gap", "second-gap")
    radii = dict(zip(ids, [6.4e6] * 4, strict=True))
    a = dict(zip(ids, [6.4e7, -6.4e7, 6.4e7, 0], strict=True))
    calls = []

    def evaluate(keys, h):
        calls.append((keys, h.m_as(u.m).copy()))
        r = np.array([radii[k] for k in keys])
        amplitudes = np.array([a[k] for k in keys])
        missing = [len(calls) == 2 and k == "second-gap" for k in keys]
        return keys, amplitudes / (r + h.m_as(u.m)) * P, missing

    gamma = ids, [10] * 4 * u.m / u.s**2, [False] * 4
    terrain = ids, [0, -1200, np.nan, 800] * u.m, [False, False, True, False]
    density = [1000, 2670, np.nan, 1500] * u.kg / u.m**3
    result = _shifted_geoid_samples(
        ids, evaluate, gamma=gamma, terrain=terrain, density=density, G=G
    )
    assert calls[0][0] == ids
    np.testing.assert_array_equal(calls[0][1], [0] * 4)
    assert calls[1][0] == ("positive", "negative", "second-gap")
    np.testing.assert_array_equal(calls[1][1], [1, -1, 0])
    assert result.ids == ids
    assert result.first_mask.tolist() == [False, False, True, False]
    assert result.mask.tolist() == [False, False, True, True]
    np.testing.assert_allclose(result.first_approximation.m_as(u.m), [1, -1, np.nan, 0])
    # Independent spherical-shell correction is positive for positive or
    # negative terrain height; subtract it in both approximations.
    correction = (
        2
        * np.pi
        * G.magnitude
        * np.array([1000, 2670, 0, 1500])
        * np.array([0, -1200, 0, 800]) ** 2
        / 10
    )
    correction[2] = np.nan
    np.testing.assert_allclose(
        result.topographic_correction.m_as(u.m), correction, rtol=2e-15, atol=0
    )
    np.testing.assert_allclose(
        result.n70.m_as(u.m),
        [1, -1 - correction[1], np.nan, -correction[3]],
        rtol=2e-15,
        atol=0,
    )
    expected = [
        6.4e7 / (6.4e6 + 1) / 10,
        -6.4e7 / (6.4e6 - 1) / 10 - correction[1],
        np.nan,
        np.nan,
    ]
    np.testing.assert_allclose(result.n71.m_as(u.m), expected, rtol=2e-15, atol=0)
    assert result.terrain is terrain
    assert result.ellipsoid_potential[0] == result.shifted_potential[0] == ids
    assert np.isnan(result.shifted_potential[1].magnitude[2:]).all()


def test_varying_density_and_all_missing():
    ids = ("a", "b")
    gamma = ids, [9, 10] * u.m / u.s**2, [False, False]
    terrain = ids, [800, -800] * u.m, [False, False]
    density = [1000, 2800] * u.kg / u.m**3
    calls = []

    def evaluate(keys, h):
        calls.append(keys)
        return keys, np.zeros(len(keys)) * P, [False] * len(keys)

    result = _shifted_geoid_samples(
        ids, evaluate, gamma=gamma, terrain=terrain, density=density, G=G
    )
    expected = 2 * np.pi * G.magnitude * 800**2 * np.array([1000 / 9, 2800 / 10])
    for q in (result.n70, result.n71):
        np.testing.assert_allclose(q.m_as(u.m), -expected, rtol=2e-15, atol=0)
    calls.clear()
    missing_terrain = ids, [np.nan, np.nan] * u.m, [True, True]
    result = _shifted_geoid_samples(
        ids, evaluate, gamma=gamma, terrain=missing_terrain, density=density, G=G
    )
    assert calls == [ids]
    assert result.mask.all() and np.isnan(result.n71.magnitude).all()


def test_reject_misaligned_second_pass():
    ids = ("a", "b")
    gamma = ids, [10, 10] * u.m / u.s**2, [False, False]
    terrain = ids, [0, 0] * u.m, [False, False]

    def evaluate(keys, h):
        if np.any(h.magnitude):
            keys = keys[::-1]
        return keys, [10] * len(keys) * P, [False] * len(keys)

    with pytest.raises(ValueError, match="sample support"):
        _shifted_geoid_samples(
            ids,
            evaluate,
            gamma=gamma,
            terrain=terrain,
            density=1000 * u.kg / u.m**3,
            G=G,
        )


def test_evaluator_reuses_work_array():
    ids = ("p",)
    common = [10.0] * P

    def evaluate(keys, h):
        common.magnitude[:] = 10 - h.m_as(u.m)
        return keys, common, [False]

    result = _shifted_geoid_samples(
        ids,
        evaluate,
        gamma=(ids, [10] * u.m / u.s**2, [False]),
        terrain=(ids, [0] * u.m, [False]),
        density=2000 * u.kg / u.m**3,
        G=G,
    )
    np.testing.assert_array_equal(result.ellipsoid_potential[1].magnitude, [10])
    np.testing.assert_array_equal(result.shifted_potential[1].magnitude, [9])
