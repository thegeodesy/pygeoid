from math import pi

import numpy as np
import pytest
from thegeodesy import u

from pygeoid.estimation._shell_density_contrast import _shell_density_contrast

DEN = u.kg / u.m**3
GUNIT = u.m**3 / u.kg / u.s**2
ACC = u.m / u.s**2
G = 6.67430e-11


def solve(left, right, lm, rm, *, target=(3, 4), gravitational_constant=G * GUNIT):
    def stack(pair):
        r, d = pair
        return np.asarray(r) * u.m, np.asarray(d) * DEN

    return _shell_density_contrast(
        *stack(left),
        *stack(right),
        evaluation_radius=np.asarray(target) * u.m,
        gravitational_constant=gravitational_constant,
        left_modes={k: np.asarray(v) * DEN for k, v in lm.items()},
        right_modes={k: np.asarray(v) * DEN for k, v in rm.items()},
    )


def mass(r, d):
    return 4 * pi / 3 * np.dot(np.diff(np.asarray(r, dtype=float) ** 3), d)


def test_shared_and_independent_density_directions_unequal_stacks():
    left, right = ([0, 1, 2], [1000, -200]), ([1, 3], [300])
    lm = {"common": [3, -2], "left only": [2, 1]}
    rm = {"right only": [4], "common": [3]}
    result = solve(left, right, lm, rm)
    r = np.array([3.0, 4.0])  # first point on the exterior boundary of right stack
    ma, mb = mass(*left), mass(*right)
    assert result.left.mass.m_as(u.kg) == pytest.approx(ma, rel=4e-15)
    assert result.right.mass.m_as(u.kg) == pytest.approx(mb, rel=4e-15)
    assert result.contrast.mass.m_as(u.kg) == pytest.approx(ma - mb, rel=4e-15)
    np.testing.assert_allclose(
        result.contrast.attraction.m_as(ACC), G * (ma - mb) / r**2, rtol=4e-15, atol=0
    )
    assert tuple(result.contrast.responses) == ("common", "left only", "right only")
    signed_mass = np.array(
        [
            mass(left[0], lm["common"]) - mass(right[0], rm["common"]),
            mass(left[0], lm["left only"]),
            -mass(right[0], rm["right only"]),
        ]
    )
    for i, key in enumerate(result.contrast.responses):
        assert result.contrast.mass_responses[key].m_as(u.kg) == pytest.approx(
            signed_mass[i], rel=4e-15
        )
        np.testing.assert_allclose(
            result.contrast.responses[key].m_as(ACC),
            G * signed_mass[i] / r**2,
            rtol=4e-15,
            atol=0,
        )
    # Explicit fixed geometry: absence of a mode on one side is zero effect.
    np.testing.assert_array_equal(result.left.responses["right only"].m_as(ACC), 0)
    np.testing.assert_array_equal(result.right.responses["left only"].m_as(ACC), 0)
    # If the labels are declared independent standardised modes, the
    # inferred covariance uses the *joined* response columns; this explicit
    # assumption belongs to this test, not to the shell helper.
    matrix = G * np.outer(r**-2, signed_mass)
    observed = np.column_stack(
        [v.m_as(ACC) for v in result.contrast.responses.values()]
    )
    np.testing.assert_allclose(
        observed @ observed.T, matrix @ matrix.T, rtol=8e-15, atol=0
    )
    reverse = solve(right, left, rm, lm)
    np.testing.assert_array_equal(
        reverse.contrast.attraction.m_as(ACC), -result.contrast.attraction.m_as(ACC)
    )
    for key in result.contrast.responses:
        np.testing.assert_array_equal(
            reverse.contrast.responses[key].m_as(ACC),
            -result.contrast.responses[key].m_as(ACC),
        )


def test_equal_shell_common_cancels_exactly_independent_does_not():
    stack = ([1, 2], [2700])
    r = np.array([2.0, 3.0])
    same = solve(stack, stack, {"density": [5]}, {"density": [5]}, target=r)
    assert (
        same.contrast.mass.m_as(u.kg)
        == same.contrast.mass_responses["density"].m_as(u.kg)
        == 0
    )
    np.testing.assert_array_equal(same.contrast.attraction.m_as(ACC), 0)
    np.testing.assert_array_equal(same.contrast.responses["density"].m_as(ACC), 0)
    separate = solve(
        stack, stack, {"density left": [5]}, {"density right": [5]}, target=r
    )
    expected = G * mass([1, 2], [5]) / r**2
    np.testing.assert_allclose(
        separate.contrast.responses["density left"].m_as(ACC),
        expected,
        rtol=4e-15,
        atol=0,
    )
    np.testing.assert_array_equal(
        separate.contrast.responses["density right"].m_as(ACC),
        -separate.contrast.responses["density left"].m_as(ACC),
    )
    # Independent standardised errors do not cancel just because their
    # numerical amplitudes happen to match. Their explicit variance doubles.
    variance = sum(v.m_as(ACC) ** 2 for v in separate.contrast.responses.values())
    np.testing.assert_allclose(variance, 2 * expected**2, rtol=8e-15, atol=0)
    # Same uniform material divided into two adjacent layers still cancels
    # against a single shell with the same density and source direction.
    partition = solve(
        ([1, 1.5, 2], [2700, 2700]),
        stack,
        {"density": [5, 5]},
        {"density": [5]},
        target=r,
    )
    np.testing.assert_array_equal(partition.contrast.attraction.m_as(ACC), 0)
    np.testing.assert_array_equal(partition.contrast.responses["density"].m_as(ACC), 0)


def test_invalid_density_modes_or_geometry():
    stack = ([1, 2], [1])
    for left, right, lm, rm, opts in (
        (stack, stack, {}, {}, {}),
        (stack, stack, {" ": [1]}, {}, {}),
        (stack, stack, {"a": [1, 2]}, {}, {}),
        (stack, stack, {"a": [np.nan]}, {}, {}),
        (stack, stack, {"a": [1]}, {}, {"target": 1.5}),
        (stack, stack, {"a": [1]}, {}, {"gravitational_constant": 0 * GUNIT}),
        (([2, 1], [1]), stack, {"a": [1]}, {}, {}),
    ):
        with pytest.raises(ValueError):
            solve(left, right, lm, rm, **opts)
    one = solve(stack, stack, {}, {"right": [1]}, target=2)
    assert one.contrast.responses["right"].m_as(ACC) < 0
    assert one.left.responses["right"].m_as(ACC) == 0


def test_padded_source_label_cannot_split_a_common_density():
    stack = ([1, 2], [2700])
    with pytest.raises(ValueError):
        solve(stack, stack, {"density": [5]}, {"density ": [5]})
