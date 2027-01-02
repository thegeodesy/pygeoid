from math import sqrt
from uuid import UUID

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.fields import FieldSites, VectorSamples
from thegeodesy.geometry import Ellipsoid, Position, Site
from thegeodesy.metrology import Quantity, Source
from thegeodesy.referencing import Epoch

from pygeoid.models._vector_norm_contrast import _vector_norm_contrast

ACC = u.m / u.s**2
E = Ellipsoid("S", "Earth", 2 * u.m, 0)
T = Epoch(2451545, scale="tt")


def _sites(ids, *, polar=()):
    return FieldSites(
        {
            key: Site(
                key,
                Position(([0, 0, 2] if key in polar else [2, 0, 0]) * u.m, E, "F", T),
            )
            for key in ids
        }
    )


def _vector(sites, rows, *, frame="F", mask=None):
    mask = [False] * len(sites.ids) if mask is None else mask
    return VectorSamples(
        sites,
        tuple(
            ObservationVector(
                sites.ids,
                Quantity.stack(
                    row[i]
                    if isinstance(row[i], Quantity)
                    else Quantity.exact(row[i] * ACC)
                    for row in rows
                ),
                mask,
            )
            for i in range(3)
        ),
        frame,
    )


def _nominal(rows, unit=ACC):
    return rows.values.nominal.m_as(unit)


def test_opposing_vectors_exact_zero_and_masks():
    ids = ("opposed", "orthogonal", "zero", "left missing", "right missing")
    sites = _sites(ids)
    right_order = ids[::-1]
    right_sites = FieldSites({key: sites.points[key] for key in right_order})
    left = _vector(
        sites,
        [(3, 0, 0), (0, 4, 0), (0, 0, 0), (9, 0, 0), (0, 8, 0)],
        mask=[False, False, False, True, False],
    )
    right = _vector(
        right_sites,
        [(0, 2, 0), (0, 0, 0), (0, 0, 0), (3, 0, 0), (-3, 0, 0)],
        mask=[True, False, False, False, False],
    )
    out = _vector_norm_contrast(left, right, unit=u.mGal)
    assert out.ids == ids
    assert out.comparison.normal_cartesian.sites.ids == ids
    # Opposite vectors have equal norms but a magnitude-six residual;
    # orthogonal lengths 4 and 3 have residual 5 but signed gap +1.
    np.testing.assert_allclose(
        _nominal(out.norm_of_difference), [6, 5, 0, 0, 0], rtol=0, atol=2e-15
    )
    np.testing.assert_array_equal(_nominal(out.difference_of_norms), [0, 1, 0, 0, 0])
    np.testing.assert_allclose(
        _nominal(out.norm_of_difference, u.mGal),
        [600000, 500000, 0, 0, 0],
        rtol=0,
        atol=1e-10,
    )
    assert out.norm_of_difference.values.nominal.units == u.mGal
    assert out.difference_of_norms.values.nominal.units == u.mGal
    expected_mask = (False, False, False, True, True)
    assert out.norm_of_difference.mask == out.difference_of_norms.mask == expected_mask
    assert (
        out.residual_status
        == out.magnitude_status
        == ("available",) * 3 + ("missing",) * 2
    )
    reverse = _vector_norm_contrast(right, left, unit=ACC)
    np.testing.assert_array_equal(_nominal(reverse.norm_of_difference), [0, 0, 0, 5, 6])
    np.testing.assert_array_equal(
        _nominal(reverse.difference_of_norms), [0, 0, 0, -1, 0]
    )
    assert left.components[0].mask == (False, False, False, True, False)
    assert right.components[0].mask == (True, False, False, False, False)


def test_common_rotated_basis_and_shared_signed_responses():
    sites = _sites(("equator", "pole"), polar=("pole",))
    common = Source("shared x", True, UUID(int=1))
    independent = Source("east", True, UUID(int=2))
    x = Quantity.from_responses(1 * ACC, {common: [[0.2]]})
    east = Quantity.from_responses(3 * ACC, {independent: [[0.4]]})
    # Equator at X axis: NED=(Z,Y,-X), ENU=(Y,Z,X).
    # At pole meridian 0 NED=(-X,Y,-Z); ENU at +90=(−X,−Y,Z).
    # Both rows are same actual Cartesian vectors (1,3,2) and (1,1,2).
    left = _vector(sites, [(2, east, -x), (-x, east, -2)], frame="NED")
    right = _vector(sites, [(1, 2, x), (-x, -1, 2)], frame="ENU")
    out = _vector_norm_contrast(
        left,
        right,
        unit=ACC,
        left_pole_longitudes={"pole": 0 * u.deg},
        right_pole_longitudes={"pole": 90 * u.deg},
    )
    np.testing.assert_allclose(_nominal(out.norm_of_difference), 2, rtol=0, atol=2e-14)
    np.testing.assert_allclose(
        _nominal(out.difference_of_norms), sqrt(14) - sqrt(6), rtol=0, atol=2e-14
    )
    # Residual norm only depends on the east source because shared x
    # cancels; individual norms give signed x derivative difference.
    residual = out.norm_of_difference.values.responses
    assert common not in residual or not residual[common].nnz
    np.testing.assert_allclose(
        residual[independent].toarray()[:, 0], 0.4, rtol=0, atol=2e-14
    )
    gap = out.difference_of_norms.values.responses
    np.testing.assert_allclose(
        gap[common].toarray()[:, 0],
        0.2 * (1 / sqrt(14) - 1 / sqrt(6)),
        rtol=0,
        atol=2e-14,
    )
    np.testing.assert_allclose(
        gap[independent].toarray()[:, 0], 0.4 * 3 / sqrt(14), rtol=0, atol=2e-14
    )
    with pytest.raises(ValueError):
        _vector_norm_contrast(
            left, right, unit=ACC
        )  # explicit polar meridians required


def test_exact_and_uncertain_zero_have_distinct_scalar_support():
    sites = _sites(("shared", "uncertain residual", "uncertain operand", "exact zero"))
    shared = Source("shared", True, UUID(int=3))
    unresolved = Source("unresolved", False, UUID(int=4))
    same = Quantity.from_responses(2 * ACC, {shared: [[0.5]]})
    uncertain = Quantity.from_responses(2 * ACC, {unresolved: [[1.0]]})
    uncertain_zero = Quantity.from_responses(0 * ACC, {unresolved: [[1.0]]})
    left = _vector(
        sites, [(same, 0, 0), (uncertain, 0, 0), (uncertain_zero, 0, 0), (0, 0, 0)]
    )
    right = _vector(sites, [(same, 0, 0), (2, 0, 0), (uncertain_zero, 0, 0), (0, 0, 0)])
    out = _vector_norm_contrast(left, right, unit=ACC)
    # Row 0 shared source cancels, so residual zero is *exact*. At row 1
    # uncertain residual norm is nondifferentiable, but both operand norms
    # regular and their signed unresolved response remains. At row 2
    # identical uncertain operands cancel as vectors, not as norms.
    assert out.norm_of_difference.mask == (False, True, False, False)
    assert out.difference_of_norms.mask == (False, False, True, False)
    assert out.residual_status == (
        "available",
        "singular norm",
        "available",
        "available",
    )
    assert out.magnitude_status == (
        "available",
        "available",
        "singular norm",
        "available",
    )
    np.testing.assert_array_equal(_nominal(out.norm_of_difference), 0)
    np.testing.assert_array_equal(_nominal(out.difference_of_norms), 0)
    assert not out.norm_of_difference.values.responses
    np.testing.assert_array_equal(
        out.difference_of_norms.values.responses[unresolved].toarray()[:, 0],
        [0, 1, 0, 0],
    )
    assert (
        out.comparison.vector_residual.components[0]
        .values.responses[unresolved]
        .toarray()[1, 0]
        == 1
    )


def test_reject_unmatched_support_and_wrong_unit():
    a = _vector(_sites(("a",)), [(1, 0, 0)])
    other = _vector(_sites(("b",)), [(1, 0, 0)])
    with pytest.raises(ValueError, match="identities"):
        _vector_norm_contrast(a, other, unit=ACC)
    with pytest.raises(ValueError, match="unit"):
        _vector_norm_contrast(a, a, unit=u.m)
    shifted = FieldSites({"a": Site("a", Position([3, 0, 0] * u.m, E, "F", T))})
    with pytest.raises(ValueError, match="positions"):
        _vector_norm_contrast(a, _vector(shifted, [(1, 0, 0)]), unit=ACC)
