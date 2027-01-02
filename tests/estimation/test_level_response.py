"""Signed local level response for both coordinate directions."""

from uuid import UUID

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.metrology import Quantity, Source

from pygeoid.estimation._level_response import _level_response

POT = u.m**2 / u.s**2
ACC = u.m / u.s**2
IDS = ("a", "b")
OPTIONS = dict(potential_tol=1e-9 * POT, minimum_gradient=0.1 * ACC)


def exact(values, unit, ids=IDS, mask=None):
    return ObservationVector(
        ids, Quantity.exact(np.asarray(values, dtype=float) * unit), mask
    )


def measured(values, unit, modes, ids=IDS, mask=None):
    return ObservationVector(
        ids,
        Quantity.from_responses(
            np.asarray(values, dtype=float) * unit,
            {
                source: np.asarray(response, dtype=float)[:, None]
                for source, response in modes.items()
            },
        ),
        mask,
    )


def response(rows, source):
    matrix = rows.values.responses.get(source)
    return np.zeros(len(rows.ids)) if matrix is None else matrix.toarray()[:, 0]


def test_inverse_square_radial_derivative_and_shared_target_modes():
    common = Source("common unresolved zero", False, UUID(int=1))
    mass = Source("mass", True, UUID(int=2))
    target_mode = Source("target", True, UUID(int=3))
    slope = Source("slope only", False, UUID(int=4))
    gm = 300.0
    r = np.array([10.0, 15.0])
    w = gm / r
    d = -gm / r**2
    h = exact(r, u.m)
    model = measured(w, POT, {common: [1, 2], mass: 3 / r})
    target = measured(
        w, POT, {common: [1, 2], mass: [0.4, 0.5], target_mode: [-0.2, 0.3]}
    )
    derivative = measured(d, ACC, {slope: [1, 2]})
    out = _level_response(
        h,
        model.take(IDS[::-1]),
        target.take(IDS[::-1]),
        derivative.take(IDS[::-1]),
        direction="radial",
        **OPTIONS,
    )
    assert out.direction == "radial" and out.height.ids == IDS
    np.testing.assert_array_equal(out.height.values.nominal.m_as(u.m), r)
    np.testing.assert_array_equal(out.residual.values.nominal.m_as(POT), [0, 0])
    np.testing.assert_allclose(
        out.inverse_derivative.values.nominal.m_as(u.s**2 / u.m),
        1 / d,
        atol=2e-16,
        rtol=0,
    )
    # Independent analytic inverse r=GM/W, differentiated along supplied
    # joint mass/target and target-only source directions.
    expected_mass = 3 / w - gm * np.array([0.4, 0.5]) / w**2
    expected_target = -gm * np.array([-0.2, 0.3]) / w**2
    np.testing.assert_allclose(
        response(out.height, mass), expected_mass, atol=3e-16, rtol=0
    )
    np.testing.assert_allclose(
        response(out.height, target_mode), expected_target, atol=3e-16, rtol=0
    )
    np.testing.assert_array_equal(response(out.height, common), 0)
    assert (
        slope in out.derivative.values.responses
        and slope not in out.height.values.responses
    )
    expected = np.column_stack((expected_mass, expected_target))
    np.testing.assert_allclose(
        out.height.values.covariance(out.height.values).m_as(u.m**2),
        expected @ expected.T,
        atol=1e-16,
        rtol=0,
    )
    # Independent finite perturbation of the exact inverse.
    eps = 1e-4
    plus = (gm + eps * 3) / (w + eps * np.array([0.4, 0.5]))
    minus = (gm - eps * 3) / (w - eps * np.array([0.4, 0.5]))
    np.testing.assert_allclose(
        (plus - minus) / (2 * eps), expected_mass, atol=3e-10, rtol=0
    )


def test_mixed_signed_normal_gradients_restore_original_residual_and_gain():
    source = Source("common target perturbation", True)
    h = exact([2, 4], u.m)
    w = measured([10 + 1e-10, 20 - 2e-10], POT, {source: [0.2, 0.3]})
    target = measured([10, 20], POT, {source: [0.6, 0.7]})
    d = exact([2, -4], ACC)
    result = _level_response(h, w, target, d, direction="normal", **OPTIONS)
    # W1(h)=2h+6 and W2(h)=36-4h: positive and negative simple-root
    # derivatives imply opposite signed responses for identical dW0-dW.
    np.testing.assert_allclose(
        response(result.height, source), [0.2, -0.1], atol=3e-16, rtol=0
    )
    np.testing.assert_array_equal(
        result.inverse_derivative.values.nominal.m_as(u.s**2 / u.m), [0.5, -0.25]
    )
    np.testing.assert_array_equal(
        result.residual.values.nominal.m_as(POT),
        w.values.nominal.m_as(POT) - target.values.nominal.m_as(POT),
    )
    np.testing.assert_allclose(
        response(result.residual, source), [-0.4, -0.4], atol=3e-16, rtol=0
    )


def test_masked_singular_gradient_and_scalar_target():
    mode = Source("target", True)
    h = exact([1, 2], u.m)
    w = exact([10, 999], POT, mask=[False, True])
    d = exact([0.1, 0], ACC)
    target = Quantity.from_responses(10 * POT, {mode: [[0.5]]})
    out = _level_response(h, w, target, d, direction="normal", **OPTIONS)
    assert out.height.mask == (False, True)
    np.testing.assert_array_equal(
        out.inverse_derivative.values.nominal.m_as(u.s**2 / u.m), [10, 0]
    )
    np.testing.assert_array_equal(response(out.height, mode), [5, 0])


@pytest.mark.parametrize("gradient", [0, -0.01, 0.01])
def test_singular_and_poor_gradient_refused(gradient):
    h, w = exact([1, 2], u.m), exact([10, 10], POT)
    with pytest.raises(ValueError, match="Singular"):
        _level_response(
            h,
            w,
            Quantity.exact(10 * POT),
            exact([gradient, -1], ACC),
            direction="radial",
            **OPTIONS,
        )


def test_invalid_identity_direction_and_residual():
    h, w, d = exact([1, 2], u.m), exact([10, 10], POT), exact([-1, -2], ACC)
    for target in (exact([10, 10], POT, ids=("a", "c")), exact([10, 20], POT)):
        with pytest.raises(ValueError):
            _level_response(h, w, target, d, direction="radial", **OPTIONS)
    with pytest.raises(ValueError, match="direction"):
        _level_response(h, w, w, d, direction="magnitude", **OPTIONS)
