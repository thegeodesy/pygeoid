from uuid import UUID

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.metrology import Quantity, Source
from thegeodesy.referencing.heights import VerticalReference

from pygeoid.reductions._slab_samples import _slab_samples
from pygeoid.reductions._topographic_slab import _topographic_slab

G = 6.6743e-11
GU = u.m**3 / u.kg / u.s**2
RHO = u.kg / u.m**3
ACC = u.m / u.s**2
REF = VerticalReference("local", "invented slab face", None)


def _case():
    ids = ("land", "below", "zero", "missing")
    joint = Source("joint", True, UUID(int=1))
    density_common = Source("density", True, UUID(int=2))
    common_field = Source("field only", True, UUID(int=3))
    unresolved = Source("unresolved height", False, UUID(int=4))
    h = np.array([100.0, -200.0, 0.0, 50.0])
    dh = np.array([1.0, 2.0, 0.0, 9.0])
    da = np.array([0.1, -0.2, 0.3, 0.4])
    field = ObservationVector(
        ids,
        Quantity.from_responses(
            np.full(4, 9.8) * ACC, {joint: da[:, None], common_field: np.ones((4, 1))}
        ),
    )
    elevation = ObservationVector(
        ids,
        Quantity.from_responses(
            h * u.m,
            {joint: dh[:, None], unresolved: np.array([[0.0], [1.0], [0.0], [0.0]])},
        ),
        [False, False, False, True],
    )

    def rho(value, d):
        return Quantity.from_responses(
            value * RHO, {joint: [[d]], density_common: [[5.0]]}
        )

    first = rho(2670, 2), rho(1645, -3)
    second = rho(2500, 4), rho(1475, 1)
    return (
        field,
        elevation,
        first,
        second,
        joint,
        density_common,
        common_field,
        unresolved,
    )


def _solve(field, elevation, first, second, **changes):
    opts = dict(
        reference=REF,
        first_density=first,
        second_density=second,
        gravitational_constant=G * GU,
    )
    return _slab_samples(field, elevation, **(opts | changes))


def _mode(vector, source):
    value = vector.values.responses.get(source)
    return np.zeros(len(vector.ids)) if value is None else value.toarray()[:, 0]


def test_signed_comparison_and_shared_modes():
    field, h, a, b, joint, density_common, common_field, unresolved = _case()
    result = _solve(field, h, a, b)
    assert (
        result.original is field and result.elevation is h and result.reference is REF
    )
    assert result.first.ids == result.second.ids == result.difference.ids == field.ids
    assert result.difference.mask == (False, False, False, True)
    assert result.original.mask == (False, False, False, False)
    k = 2 * np.pi * G
    H = np.array([100.0, -200.0, 0.0, 0.0])
    ra, rb = np.array([2670, 1645, 2670, 0]), np.array([2500, 1475, 2500, 0])
    expected = -k * H * (rb - ra)
    np.testing.assert_allclose(
        result.difference.values.nominal.m_as(ACC), expected, atol=2e-20, rtol=0
    )
    assert expected[0] > 0 and expected[1] < 0 and expected[2] == 0
    for term, corrected, density in (
        (result.first_term, result.first, ra),
        (result.second_term, result.second, rb),
    ):
        np.testing.assert_allclose(
            term.values.nominal.m_as(ACC), -k * H * density, atol=2e-19, rtol=0
        )
        np.testing.assert_allclose(
            corrected.values.nominal.m_as(ACC),
            9.8 - k * H * density,
            atol=2e-15,
            rtol=0,
        )
    # Signed common source, including the shared elevation and density path;
    # the uncorrected field path cancels exactly from the difference.
    dr = np.array([2.0, 4.0, 2.0, 0.0])
    dh = np.array([1.0, 2.0, 0.0, 0.0])
    expected_mode = -k * (H * dr + (rb - ra) * dh)
    np.testing.assert_allclose(
        _mode(result.difference, joint), expected_mode, atol=2e-20, rtol=0
    )
    np.testing.assert_array_equal(_mode(result.difference, common_field), 0)
    np.testing.assert_array_equal(_mode(result.difference, density_common), 0)
    np.testing.assert_allclose(
        _mode(result.difference, unresolved),
        -k * (rb - ra) * [0, 1, 0, 0],
        atol=2e-20,
        rtol=0,
    )
    assert not unresolved.known
    assert np.array_equal(_mode(result.first, common_field), np.ones(4))
    da = np.array([0.1, -0.2, 0.3, 0.4])
    expected_first = da - k * (H * np.array([2, -3, 2, 0]) + ra * dh)
    np.testing.assert_allclose(
        _mode(result.first, joint), expected_first, atol=3e-17, rtol=0
    )

    # Direct finite differences of the density-change expression on both sides
    # of the reference, not differences of two rounded 9.8 m/s² fields.
    def evaluate(eps):
        return -k * (H + eps * dh) * (rb - ra + eps * dr)

    eps = 1e-3
    fd = (evaluate(eps) - evaluate(-eps)) / (2 * eps)
    np.testing.assert_allclose(_mode(result.difference, joint), fd, atol=3e-17, rtol=0)
    np.testing.assert_allclose(
        np.outer(expected_mode, expected_mode), np.outer(fd, fd), atol=2e-23, rtol=0
    )
    for density, corrected in ((a, result.first), (b, result.second)):
        legacy, valid = _topographic_slab(
            field.values,
            h.values,
            land_density=density[0].nominal,
            submerged_density=density[1].nominal,
            gravitational_constant=G * GU,
            mask=h.mask,
            restore=False,
        )
        np.testing.assert_array_equal(valid, [True, True, True, False])
        np.testing.assert_allclose(
            corrected.values.nominal.m_as(ACC),
            legacy.nominal.m_as(ACC),
            atol=2e-15,
            rtol=0,
        )
    same = _solve(field, h, a, a)
    np.testing.assert_array_equal(same.difference.values.nominal.m_as(ACC), 0)
    for response in same.difference.values.responses.values():
        assert response.nnz == 0


def test_zero_boundary_masks_and_invalid_support():
    field, h, a, b, *_ = _case()
    uncertain_zero = ObservationVector(
        h.ids, Quantity(h.values.nominal, uncertainty=1), h.mask
    )
    with pytest.raises(ValueError, match="zero height"):
        _solve(field, uncertain_zero, a, b)
    both_same = (a[0], a[0])
    out = _solve(field, uncertain_zero, both_same, both_same)
    np.testing.assert_array_equal(out.difference.values.nominal.m_as(ACC), 0)
    masked_field = field.with_mask([False, False, True, False])
    out = _solve(masked_field, uncertain_zero, a, b)
    assert out.difference.mask == (False, False, True, True)
    assert out.first_term.values.nominal.m_as(ACC)[2] == 0
    with pytest.raises(ValueError, match="aligned"):
        _solve(field, h.take(reversed(h.ids)), a, b)
    with pytest.raises(ValueError, match="nonnegative"):
        _solve(field, h, (-1 * RHO, a[1]), b)
    with pytest.raises(ValueError):
        _solve(field, h, a, b, reference=None)
    with pytest.raises(ValueError):
        _solve(field, h, a, b, gravitational_constant=0 * GU)
    with pytest.raises(ValueError):
        _solve(field, h, ([1, 2] * RHO, a[1]), b)


def test_common_large_field_does_not_erase_small_slab_change():
    field = ObservationVector(["a"], Quantity.exact([1e12] * ACC))
    h = ObservationVector(["a"], Quantity.exact([1] * u.m))
    out = _solve(field, h, (2000 * RHO, 2000 * RHO), (2001 * RHO, 2001 * RHO))
    assert (
        out.first.values.nominal.magnitude[0] == out.second.values.nominal.magnitude[0]
    )
    assert out.difference.values.nominal.magnitude[0] == pytest.approx(
        -2 * np.pi * G, rel=2e-15, abs=0
    )
