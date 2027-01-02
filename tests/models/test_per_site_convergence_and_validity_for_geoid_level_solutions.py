from decimal import Decimal, localcontext

import numpy as np
import pytest
from thegeodesy import u

from pygeoid.models._level_iteration import _level_iteration

P = u.m**2 / u.s**2
D = u.m / u.s**2


def solve(ids, w, d, **kwargs):
    params = dict(
        datum=0 * P,
        lower=np.full(len(ids), -10) * u.m,
        upper=np.full(len(ids), 10) * u.m,
        height_tol=1e-5 * u.m,
        potential_tol=1e-4 * P,
    )
    return _level_iteration(ids, w, d, **(params | kwargs))


def test_rotating_sphere_independent_roots():
    ids = ("polar", "equatorial", "midlatitude")
    cos2 = dict(zip(ids, [0, 1, 0.5], strict=True))
    gm, radius, omega = 3.6e14, 6e6, 7.29e-5
    target = 6e7
    calls = []

    def w(keys, h):
        calls.append((keys, h.m_as(u.m).copy()))
        r = radius + h.m_as(u.m)
        return (
            keys,
            (gm / r + omega**2 * r**2 / 2 * np.array([cos2[k] for k in keys])) * P,
            [False] * len(keys),
        )

    def d(keys, h):
        r = radius + h.m_as(u.m)
        return (
            keys,
            (-gm / r**2 + omega**2 * r * np.array([cos2[k] for k in keys])) * D,
            [False] * len(keys),
        )

    # Independently invert the cubic using 50-digit arithmetic; no
    # candidate calculation contributes to the reference roots.
    expected = []
    with localcontext() as ctx:
        ctx.prec = 50
        for k in ids:
            a = Decimal("7.29e-5") ** 2 * Decimal(str(cos2[k])) / 2
            lo, hi = Decimal("-100"), Decimal("20000")
            for _ in range(160):
                h = (lo + hi) / 2
                x = h + Decimal("6000000")
                if Decimal("3.6e14") + a * x**3 > Decimal("6e7") * x:
                    lo = h
                else:
                    hi = h
            expected.append(float((lo + hi) / 2))

    ans = solve(
        ids,
        w,
        d,
        datum=target * P,
        lower=[-0.1, 0, -1] * u.km,
        upper=[0.1, 20, 12] * u.km,
    )
    assert ans.ids == ids
    assert not ans.mask.any()
    np.testing.assert_allclose(ans.height.m_as(u.m), expected, atol=1e-5, rtol=0)
    np.testing.assert_allclose(
        ans.residual.m_as(P), w(ids, ans.height)[1].m_as(P) - target, atol=0, rtol=0
    )
    assert np.max(np.abs(ans.residual.m_as(P))) <= 1e-4
    assert ans.iterations[0] == 1
    assert ans.iterations[1] > ans.iterations[0]
    assert calls[3][0] == ids[1:]
    assert not np.isclose(expected[1], expected[2])
    print(
        "max height error",
        np.max(np.abs(ans.height.m_as(u.m) - expected)),
        "max potential residual",
        np.max(np.abs(ans.residual.m_as(P))),
    )


def test_mixed_support_and_counts():
    ids = ("root", "reverse", "collapsed", "absent", "gap", "jump", "endpoint")
    calls = []

    def w(keys, h):
        calls.append(keys)
        val = h.m_as(u.m)
        return (
            keys,
            np.array(
                [
                    -x
                    if k not in ("absent", "jump", "endpoint")
                    else (
                        -x + 50
                        if k == "absent"
                        else (-x + (1 if x < 0 else -1) if k == "jump" else -x - 10)
                    )
                    for k, x in zip(keys, val, strict=True)
                ]
            )
            * P,
            [k == "gap" and x == 0 for k, x in zip(keys, val, strict=True)],
        )

    def d(keys, h):
        return (
            keys,
            [1 if k == "reverse" else -1 for k in keys] * D,
            [False] * len(keys),
        )

    ans = solve(
        ids,
        w,
        d,
        lower=[-10, -10, 0, -10, -10, -10, -10] * u.m,
        upper=[10, 10, 0, 10, 10, 10, 10] * u.m,
        max_iterations=25,
    )
    assert ans.status == (
        "converged",
        "invalid_sample",
        "invalid_bracket",
        "unbracketed",
        "missing",
        "iteration_limit",
        "converged",
    )
    np.testing.assert_array_equal(
        ans.mask, [False, True, True, True, True, True, False]
    )
    np.testing.assert_array_equal(ans.iterations, [1, 0, 0, 0, 1, 25, 1])
    assert ans.height.m_as(u.m)[0] == 0
    assert ans.height.m_as(u.m)[-1] == -10
    assert np.isnan(ans.height.m_as(u.m)[1:-1]).all()
    assert np.isnan(ans.residual.m_as(P)[1:3]).all()
    assert ans.residual.m_as(P)[4] == -10
    assert abs(ans.residual.m_as(P)[5]) >= 1
    assert all("collapsed" not in call for call in calls)
    assert all("root" not in call for call in calls[3:])


@pytest.mark.parametrize("invalid", ["labels", "mask", "unit", "shape"])
def test_invalid_callback_structure(invalid):
    def w(keys, h):
        if invalid == "labels":
            return keys[::-1], -h.m_as(u.m) * P, [False, False]
        if invalid == "mask":
            return keys, -h.m_as(u.m) * P, [0, 0]
        if invalid == "unit":
            return keys, h, [False, False]
        return keys, 1 * P, [False, False]

    def d(keys, h):
        return keys, [-1, -1] * D, [False, False]

    with pytest.raises((ValueError, TypeError)):
        solve(("a", "b"), w, d)


def test_wrong_sign_and_nonmonotonicity_even_at_endpoint():
    def w(keys, h):
        x = h.m_as(u.m)
        return keys, np.where(x == 0, 90, -x - 10) * P, [False]

    def d(keys, h):
        return keys, [-1] * D, [False]

    ans = solve(("a",), w, d)
    assert ans.status == ("nonmonotone",)
    assert ans.mask[0]


def test_resolution_and_empty_active_set():
    calls = []

    def w(keys, h):
        calls.append(keys)
        return keys, np.where(h.m_as(u.m) == 1, 1, -1) * P, [False]

    def d(keys, h):
        return keys, [-1] * D, [False]

    ans = solve(("a",), w, d, lower=[1] * u.m, upper=[np.nextafter(1, 2)] * u.m)
    assert ans.status == ("resolution_limit",)
    assert ans.iterations[0] == 0
    calls.clear()
    ans = solve(("a",), w, d, lower=[2] * u.m, upper=[1] * u.m)
    assert ans.mask[0] and not calls


@pytest.mark.parametrize(
    "params",
    [
        {"height_tol": 0 * u.m},
        {"potential_tol": np.nan * P},
        {"max_iterations": True},
        {"datum": [1] * P},
        {"lower": [0, 1] * u.m},
    ],
)
def test_invalid_request(params):
    with pytest.raises(ValueError):
        solve(("a",), lambda *args: None, lambda *args: None, **params)
