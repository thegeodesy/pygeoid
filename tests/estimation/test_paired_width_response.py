"""Independent Gaussian-width contrasts and central difference checks."""

from dataclasses import replace

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.estimation._paired_width_response import _paired_width_response
from pygeoid.models import GravityModel
from pygeoid.models._gaussian_smoothing import GaussianFilter


def model():
    return GravityModel(
        name="Synthetic",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics([1, 2, -3, 4, 5, -6], [0, 0, 1, 0, -2, 3]),
    )


def filters():
    return (
        GaussianFilter(length=3 * u.rad, definition="6sigma", identity="A"),
        GaussianFilter(length=1 * u.rad, definition="halfresponse", identity="B"),
    )


def calculate(left, right, a, b, am, bm, ids):
    return _paired_width_response(
        left,
        right,
        left_filter=a,
        right_filter=b,
        left_modes=am,
        right_modes=bm,
        mode_ids=ids,
        complete=(True, True),
        previous=((), ()),
    )


def test_same_width_shared_cancellation_vs_independent_ids():
    m = model()
    a, _ = filters()
    shared = calculate(
        m,
        m,
        a,
        replace(a, identity="different history"),
        {"x": 0.5 * u.rad},
        {"x": 0.5 * u.rad},
        ["x"],
    )
    np.testing.assert_array_equal(shared.residual.coefficients.cosine, 0)
    np.testing.assert_array_equal(shared.responses["x"].cosine, 0)
    np.testing.assert_array_equal(shared.responses["x"].sine, 0)
    distinct = calculate(
        m, m, a, a, {"left": 0.5 * u.rad}, {"right": 0.5 * u.rad}, ["right", "left"]
    )
    assert distinct.mode_ids == ("right", "left")
    assert np.any(distinct.responses["left"].cosine)
    np.testing.assert_array_equal(
        distinct.responses["left"].cosine, -distinct.responses["right"].cosine
    )
    np.testing.assert_array_equal(distinct.left_weight_responses["right"], 0)
    np.testing.assert_array_equal(distinct.right_weight_responses["left"], 0)


def test_opposite_correlated_width_directions_against_independent_formula():
    a, b = filters()
    left = model()
    right = replace(
        left, coefficients=Harmonics([2, -1, 4, 3, 2, 1], [0, 0, -3, 0, 1, 2])
    )
    dl, dr = 0.8, -0.3
    result = calculate(
        left, right, a, b, {"common": dl * u.rad}, {"common": dr * u.rad}, ["common"]
    )
    n = np.array([0, 1, 1, 2, 2, 2])

    # Independent forward expression using each width definition, not
    # GaussianFilter.transfer or its analytic derivative helper.
    def trial(t, c, d):
        wa = np.exp(-0.5 * (n * (3 + t * dl) / 6) ** 2)
        wb = np.exp(-0.5 * (n * (1 + t * dr) / np.sqrt(2 * np.log(2))) ** 2)
        return wa * c - wb * d

    for channel in ("cosine", "sine"):
        c, d = getattr(left.coefficients, channel), getattr(right.coefficients, channel)
        expected = trial(0, c, d)
        np.testing.assert_allclose(
            getattr(result.residual.coefficients, channel), expected, rtol=0, atol=2e-15
        )
        errors = []
        response = getattr(result.responses["common"], channel)
        for h in (4e-3, 2e-3, 1e-3, 5e-4):
            diff = (trial(h, c, d) - trial(-h, c, d)) / (2 * h)
            errors.append(np.max(np.abs(diff - response)))
        # Central truncation is quadratic; require quartering and
        # sub-micro absolute error for order-unity coefficients.
        assert errors[-1] < 3e-7
        assert all(b < 0.3 * a for a, b in zip(errors, errors[1:]))
        assert response[0] == 0


def test_metric_width_conversion_and_zero_width_boundary():
    m = model()
    a = GaussianFilter(
        length=0 * u.km, radius=6371 * u.km, definition="6sigma", identity="zero"
    )
    b = replace(a, length=637.1 * u.km, identity="metric")
    result = calculate(m, m, a, b, {"x": 1 * u.km}, {"x": -0.1 * u.km}, ["x"])
    np.testing.assert_array_equal(result.left_weight_responses["x"], 0)
    n = np.array([0, 1, 2])
    x = n * 0.1 / 6
    expected = -(x * x) * np.exp(-x * x / 2) * (-0.1 / 637.1)
    np.testing.assert_allclose(
        result.right_weight_responses["x"], expected, atol=2e-20, rtol=2e-14
    )


def test_invalid_directions_support_and_source_order():
    m = model()
    a, b = filters()
    for modes, ids in (
        ({"x": 1 * u.m}, ["x"]),
        ({"x": 1 * u.rad}, ["bad"]),
        ({"x": 1 * u.rad}, ["x", "x"]),
    ):
        with pytest.raises(ValueError):
            calculate(m, m, a, b, modes, {}, ids)
    with pytest.raises(ValueError, match="aligned"):
        calculate(m, replace(m, frame="G"), a, b, {"x": 1 * u.rad}, {}, ["x"])
    with pytest.raises(ValueError, match="histories"):
        _paired_width_response(
            m,
            m,
            left_filter=a,
            right_filter=b,
            left_modes={"x": 1 * u.rad},
            right_modes={},
            mode_ids=["x"],
            complete=(True, True),
            previous=(("prior",), ()),
        )


def test_padded_shared_width_label_cannot_create_independent_errors():
    m = model()
    a, _ = filters()
    with pytest.raises(ValueError, match="identities"):
        calculate(m, m, a, a, {"x": 1 * u.rad}, {"x ": 1 * u.rad}, ("x", "x "))
