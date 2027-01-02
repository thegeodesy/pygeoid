"""Hand-signed slab contrast with distinct heights and density branches."""

from uuid import UUID

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.metrology import Quantity, Source
from thegeodesy.referencing.heights import VerticalReference

from pygeoid.reductions._slab_contrast import _slab_contrast

G = 6.6743e-11
GU = u.m**3 / u.kg / u.s**2
RHO = u.kg / u.m**3
ACC = u.m / u.s**2
K = 2 * np.pi * G
A = VerticalReference("local", "first face", None)
B = VerticalReference("local", "second face", None)


def solve(field, h1, h2, **changes):
    options = dict(
        first_reference=A,
        second_reference=B,
        first_density=(2670 * RHO, 1645 * RHO),
        second_density=(2500 * RHO, 1500 * RHO),
        gravitational_constant=G * GU,
    )
    return _slab_contrast(field, h1, h2, **(options | changes))


def vector(ids, data, unit, mask=None):
    return ObservationVector(ids, Quantity.exact(np.asarray(data) * unit), mask)


def response(vector, source):
    mode = vector.values.responses.get(source)
    return np.zeros(len(vector.ids)) if mode is None else mode.toarray()[:, 0]


def test_two_height_choices_branch_changes_and_union_mask():
    ids = ("cross", "below", "zero", "first-gap", "second-gap", "field-gap")
    field = vector(ids, [9.8] * 6, ACC, [False] * 5 + [True])
    h1 = vector(
        ids,
        [0.1, -0.2, 0, 0.4, -0.5, 0.6],
        u.km,
        [False, False, False, True, False, False],
    )
    h2 = vector(
        ids,
        [-50, -100, 0, 250, 100, 600],
        u.m,
        [False, False, False, False, True, False],
    )
    out = solve(field, h1, h2)
    assert (
        out.original is field
        and out.first_elevation is h1
        and out.second_elevation is h2
    )
    assert out.first_reference is A and out.second_reference is B
    assert out.first.mask == (False, False, False, True, False, True)
    assert out.second.mask == (False, False, False, False, True, True)
    assert out.difference.mask == (False, False, False, True, True, True)
    assert out.first.ids == out.second.ids == out.difference.ids == ids
    # Independent signed thickness*density hand values. The first point
    # crosses from positive land to negative submerged elevation.
    ta = -K * np.array([2670 * 100, 1645 * -200, 0, 0, 1645 * -500, 0])
    tb = -K * np.array([1500 * -50, 1500 * -100, 0, 2500 * 250, 0, 0])
    expected = np.where(out.difference.mask, 0, tb - ta)
    for term, wanted in (
        (out.first_term, ta),
        (out.second_term, tb),
        (out.difference, expected),
    ):
        np.testing.assert_allclose(
            term.values.nominal.m_as(ACC), wanted, atol=2e-19, rtol=0
        )
    np.testing.assert_allclose(
        out.first.values.nominal.m_as(ACC), 9.8 + ta, atol=2e-15, rtol=0
    )
    np.testing.assert_allclose(
        out.second.values.nominal.m_as(ACC), 9.8 + tb, atol=2e-15, rtol=0
    )
    assert expected[0] > 0 and expected[1] < 0 and expected[2] == 0


def test_shared_responses_and_large_common_field_cancels():
    ids = ("a", "b", "missing")
    joint = Source("joint", True, UUID(int=1))
    only = Source("field", True, UUID(int=2))
    field = ObservationVector(
        ids,
        Quantity.from_responses(
            np.full(3, 1e12) * ACC, {joint: [[1], [2], [3]], only: [[1], [1], [1]]}
        ),
    )
    h1 = ObservationVector(
        ids,
        Quantity.from_responses(
            np.array([100, -200, 300]) * u.m, {joint: [[2], [3], [4]]}
        ),
    )
    h2 = ObservationVector(
        ids,
        Quantity.from_responses(
            np.array([-50, -100, 200]) * u.m, {joint: [[-1], [5], [6]]}
        ),
        [False, False, True],
    )

    def rho(value, d):
        return Quantity.from_responses(value * RHO, {joint: [[d]]})

    out = solve(
        field,
        h1,
        h2,
        first_density=(rho(2670, 2), rho(1645, 3)),
        second_density=(rho(2500, 4), rho(1500, 5)),
    )
    expected = -K * np.array([1500 * -50 - 2670 * 100, 1500 * -100 - 1645 * -200, 0])
    expected_mode = -K * np.array(
        [
            1500 * -1 + 5 * -50 - (2670 * 2 + 2 * 100),
            1500 * 5 + 5 * -100 - (1645 * 3 + 3 * -200),
            0,
        ]
    )
    np.testing.assert_allclose(
        out.difference.values.nominal.m_as(ACC), expected, atol=2e-19, rtol=0
    )
    np.testing.assert_allclose(
        response(out.difference, joint), expected_mode, atol=2e-20, rtol=0
    )
    np.testing.assert_array_equal(response(out.difference, only), 0)
    # Direct term contrast is retained even where subtracting huge
    # corrected fields would lose precision.
    assert out.difference.values.nominal.m_as(ACC)[0] != 0
    assert out.difference.mask == (False, False, True)


def test_identical_and_uncertain_zero_boundaries():
    ids = ("zero", "below")
    field = vector(ids, [1, 1], ACC)
    h = vector(ids, [0, -20], u.m)
    density = (2670 * RHO, 1645 * RHO)
    out = solve(field, h, h, first_density=density, second_density=density)
    np.testing.assert_array_equal(out.difference.values.nominal.m_as(ACC), 0)
    uncertain = ObservationVector(ids, Quantity([0, -20] * u.m, uncertainty=[1, 0]))
    with pytest.raises(ValueError, match="zero height"):
        solve(field, h, uncertain)
    masked = uncertain.with_mask([True, False])
    result = solve(field, h, masked)
    assert result.difference.mask == (True, False)
    assert result.difference.values.nominal.m_as(ACC)[0] == 0


def test_invalid_label_and_mask_alignment():
    ids = ("a", "b")
    field = vector(ids, [1, 1], ACC)
    h = vector(ids, [1, -1], u.m)
    for wrong in (h.take(reversed(ids)), vector(("a", "c"), [1, -1], u.m)):
        with pytest.raises(ValueError, match="aligned"):
            solve(field, h, wrong)
    with pytest.raises(ValueError):
        vector(ids, [1, -1], u.m, [False])
    with pytest.raises(ValueError):
        solve(field, h, h, second_reference=None)
    with pytest.raises(ValueError):
        solve(field, h, h, first_density=(-1 * RHO, 1 * RHO))
    with pytest.raises(ValueError):
        solve(field, h, h, gravitational_constant=0 * GU)
