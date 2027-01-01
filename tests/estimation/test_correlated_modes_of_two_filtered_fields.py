from dataclasses import replace

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.estimation._paired_filter_modes import _paired_filter_modes
from pygeoid.models import GravityModel


def setup():
    a = GravityModel(
        name="A",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics([7, 3, 2, 4, 1, -2], [0, 0, 1, 0, -1, 2]),
        errors={"formal": Harmonics([9] * 6, [0, 0, 9, 0, 9, 9])},
    ).select(min_degree=1)
    b = replace(
        a, name="B", coefficients=Harmonics([0, 1, -1, 2, 2, 1], [0, 0, -2, 0, 1, 0])
    )
    shared = Harmonics([0, 2, -1, 1, 2, 1], [0, 0, 1, 0, -1, 2])
    x = Harmonics([0, 1, 0, -2, 1, 0], [0, 0, 2, 0, 1, 0])
    y = Harmonics([0, 0, 2, 1, -1, 2], [0, 0, -1, 0, -2, 1])
    zero = Harmonics(np.zeros(6), np.zeros(6))
    # Deliberately different insertion order from covariance source order.
    modes = {"right": (zero, y), "shared": (shared, shared), "left": (x, zero)}
    kw = dict(
        filters=[([1, 2], [-1, 2]), ([1, 2], [0.5, 1])],
        mode="residual",
        paired_modes=modes,
        mode_ids=("shared", "left", "right"),
        complete=(True, True),
        formal=np.array([[1, 0.25, 0], [0.25, 2, 0.5], [0, 0.5, 1.0]]),
        calibrated=np.array([[2, 0, -0.5], [0, 1, 0], [-0.5, 0, 3.0]]),
    )
    return a, b, kw


def pack(h):
    # Independently order C10,C11,S11,C20,C21,C22,S21,S22.
    return np.r_[h.cosine[1:3], h.sine[2], h.cosine[3:6], h.sine[4:6]]


def expected(a, b, kw, left, right):
    fa = np.repeat(left, [3, 5])
    fb = np.repeat(right, [3, 5])
    d = fa * pack(a.coefficients) - fb * pack(b.coefficients)
    response = np.column_stack(
        [
            fa * pack(kw["paired_modes"][k][0]) - fb * pack(kw["paired_modes"][k][1])
            for k in kw["mode_ids"]
        ]
    )
    rows = (slice(0, 3), slice(3, 8))
    power = np.array([np.dot(d[r], d[r]) for r in rows])
    dp = np.stack([2 * d[r] @ response[r] for r in rows])
    return d, response, power, dp


def compare(a, b, kw, out, left, right):
    d, response, power, dp = expected(a, b, kw, left, right)
    assert out.mode_ids == kw["mode_ids"]
    assert out.residual.first_degree == 1 and out.residual.degree == 2
    assert out.residual.coefficients.cosine[0] == 0 and not out.residual.errors
    np.testing.assert_array_equal(pack(out.residual.coefficients), d)
    for i, key in enumerate(out.mode_ids):
        np.testing.assert_array_equal(pack(out.responses[key]), response[:, i])
        assert out.responses[key].cosine[0] == 0
    cp = np.cumsum(power)
    jc = np.cumsum(dp, axis=0)
    for result, cov in ((out.formal, kw["formal"]), (out.calibrated, kw["calibrated"])):
        np.testing.assert_array_equal(result["degree"], [1, 2])
        np.testing.assert_allclose(result["power"], power, atol=2e-14, rtol=2e-14)
        np.testing.assert_array_equal(result["power_response"], dp)
        np.testing.assert_array_equal(result["cumulative_power_response"], jc)
        for name, j in (
            ("power", dp),
            ("amplitude", dp / (2 * np.sqrt(power)[:, None])),
            ("cumulative_power", jc),
            ("cumulative_amplitude", jc / (2 * np.sqrt(cp)[:, None])),
        ):
            np.testing.assert_allclose(
                result[name + "_response"], j, rtol=2e-14, atol=2e-14
            )
            covariance = j @ cov @ j.T
            np.testing.assert_allclose(
                result[name + "_covariance"], covariance, atol=1e-11, rtol=2e-14
            )
            np.testing.assert_allclose(
                result[name + "_variance"], np.diag(covariance), atol=1e-11, rtol=2e-14
            )


def test_common_filter_commutes_and_shared_cancels():
    a, b, kw = setup()
    after = _paired_filter_modes(a, b, **kw)
    before = _paired_filter_modes(
        a,
        b,
        **(kw | dict(mode="separate", right_filters=kw["filters"])),
    )
    compare(a, b, kw, after, [-0.5, 2], [-0.5, 2])
    assert after.mode == "residual" and before.mode == "separate"
    for key in after.responses:
        np.testing.assert_array_equal(
            pack(after.responses[key]), pack(before.responses[key])
        )
    np.testing.assert_array_equal(
        pack(after.residual.coefficients), pack(before.residual.coefficients)
    )
    # Integer/dyadic inputs make filter multiplication and subtraction
    # exactly representable for this control, not an all-float claim.
    for assumption in ("formal", "calibrated"):
        one, two = getattr(after, assumption), getattr(before, assumption)
        for key in one:
            np.testing.assert_array_equal(one[key], two[key])
    np.testing.assert_array_equal(pack(after.responses["shared"]), 0)
    np.testing.assert_array_equal(after.formal["power_response"][:, 0], 0)
    assert not np.array_equal(
        after.formal["power_covariance"], after.calibrated["power_covariance"]
    )


def test_unequal_filters_keep_signed_common_response():
    a, b, kw = setup()
    unequal = _paired_filter_modes(
        a,
        b,
        **(kw | dict(mode="separate", right_filters=[([1, 2], [1, 0.5])])),
    )
    compare(a, b, kw, unequal, [-0.5, 2], [1, 0.5])
    assert np.any(pack(unequal.responses["shared"]))
    assert np.any(unequal.formal["power_response"][:, 0])
    assert not np.array_equal(
        unequal.formal["power_covariance"],
        _paired_filter_modes(a, b, **kw).formal["power_covariance"],
    )


def test_zero_transfer_and_absent_covariance():
    a, b, kw = setup()
    r = _paired_filter_modes(
        a,
        b,
        **(kw | dict(filters=[([1, 2], [0, -1])], formal=None)),
    )
    assert r.formal is None
    np.testing.assert_array_equal(r.calibrated["degree"], [1, 2])
    np.testing.assert_array_equal(r.calibrated["amplitude_undefined"], [True, False])
    np.testing.assert_array_equal(r.calibrated["power_response"][0], 0)
    assert np.isnan(r.calibrated["amplitude_covariance"][0]).all()
    assert r.calibrated["power_covariance"][0, 0] == 0
    # A zero factor on degree zero is not equivalent to excluding that
    # degree from support. It remains an explicitly defined zero power.
    base_a = replace(a, first_degree=0)
    base_b = replace(b, first_degree=0)
    included = _paired_filter_modes(
        base_a,
        base_b,
        **(kw | dict(filters=[([0, 1, 2], [0, 1, 1])])),
    )
    np.testing.assert_array_equal(included.formal["degree"], [0, 1, 2])
    assert included.formal["amplitude_undefined"][0]


@pytest.mark.parametrize(
    "change",
    [
        {"mode_ids": ("left", "right")},
        {"mode_ids": ("shared", "shared", "right")},
        {"mode_ids": "shared"},
        {"formal": None, "calibrated": None},
        {"formal": [[1, 0, 0], [0, 1, 2], [0, 2, 1]]},
        {"complete": (True, False)},
        {"filters": [([0, 1, 2], [1, 2, 1])]},
        {"mode": "separate"},
    ],
)
def test_invalid_explicit_assumptions(change):
    a, b, kw = setup()
    with pytest.raises(ValueError):
        _paired_filter_modes(a, b, **(kw | change))


def test_bad_mode_support_and_alignment():
    a, b, kw = setup()
    with pytest.raises(ValueError):
        _paired_filter_modes(a, replace(b, frame="different"), **kw)
    with pytest.raises(ValueError):
        _paired_filter_modes(a, replace(b, gm=5 * u.m**3 / u.s**2), **kw)
    outside = Harmonics([1, 0, 0, 0, 0, 0], [0] * 6)
    # Equal invalid lower-degree responses must be rejected even though
    # subtraction would cancel them.
    bad = kw["paired_modes"] | {"shared": (outside, outside)}
    with pytest.raises(ValueError):
        _paired_filter_modes(a, b, **(kw | dict(paired_modes=bad)))
    with pytest.raises(ValueError):
        _paired_filter_modes(
            a, b, **(kw | dict(paired_modes=kw["paired_modes"] | {"left": None}))
        )
