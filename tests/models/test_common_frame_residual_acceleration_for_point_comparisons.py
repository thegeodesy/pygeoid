from math import sqrt

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.fields import FieldSites, VectorSamples
from thegeodesy.geometry import Ellipsoid, Position, Site
from thegeodesy.metrology import Quantity
from thegeodesy.referencing import Epoch

from pygeoid.models._reference_vectors import _reference_vectors

ACC = u.m / u.s**2


def sites():
    e = Ellipsoid("Sphere", "Earth", 2 * u.m, 0)
    epoch = Epoch(2451545, scale="tt")
    polar = Site("pole", Position([0, 0, 2] * u.m, e, "F", epoch))
    equator = Site("eq", Position([2, 0, 0] * u.m, e, "F", epoch))
    # Evaluation identities distinct even when physical site repeats.
    return FieldSites({"p": polar, "z": equator, "s": equator, "missing": equator})


def exact(v):
    return Quantity.exact(v * ACC)


def vector(s, rows, frame, mask):
    components = tuple(
        ObservationVector(s.ids, Quantity.stack(row[j] for row in rows), mask)
        for j in range(3)
    )
    return VectorSamples(s, components, frame)


def test_distinct_meridians_shared_sources_and_order():
    s = sites()
    order = ("missing", "s", "z", "p")
    normal_sites = FieldSites({k: s.points[k] for k in order})
    common = Quantity(0 * ACC, uncertainty=2, name="shared")
    # At north pole, NED at longitude 0: (-X,Y,-Z).
    # At meridian +90 deg, NED: (-Y,-X,-Z).
    # Both physical and normal X components contain the same signed source.
    p = vector(
        s,
        [
            (exact(-3) - common, exact(4), exact(5)),
            (exact(0), exact(0), exact(1)),
            (Quantity(0 * ACC, uncertainty=1), exact(0), exact(0)),
            (exact(1), exact(2), exact(3)),
        ],
        "NED",
        [False, False, False, True],
    )
    n = vector(
        normal_sites,
        [
            (exact(1), exact(2), exact(3)),
            (exact(0), exact(0), exact(1)),
            (exact(0), exact(0), exact(1)),
            (exact(-2), exact(-1) - common, exact(5)),
        ],
        "NED",
        [False] * 4,
    )
    out = _reference_vectors(
        p,
        n,
        physical_pole_longitudes={"p": 0 * u.deg},
        normal_pole_longitudes={"p": 90 * u.deg},
    )
    assert out.vector_residual.frame == "F"
    assert out.normal_cartesian.sites.ids == s.ids
    values = np.column_stack(
        [r.values.nominal.m_as(ACC) for r in out.vector_residual.components]
    )
    np.testing.assert_allclose(
        values, [[2, 2, 0], [0, 0, 0], [1, 0, 0], [0, 0, 0]], atol=1e-14, rtol=0
    )
    assert all(
        r.mask == (False, False, False, True) for r in out.vector_residual.components
    )
    assert tuple(row.id for row in out.rows) == s.ids
    pole, zero, singular, missing = out.rows
    assert pole.norm_difference.nominal.m_as(ACC) == pytest.approx(
        sqrt(50) - sqrt(30), abs=2e-14, rel=0
    )
    np.testing.assert_allclose(
        pole.direction.nominal.magnitude, [sqrt(0.5), sqrt(0.5), 0], atol=2e-14, rtol=0
    )
    expected = abs(3 / sqrt(50) - 1 / sqrt(30)) * 2
    assert pole.norm_difference.uncertainty.std.m_as(ACC) == pytest.approx(
        expected, abs=2e-14, rel=0
    )
    assert out.vector_residual.components[0].values[0].uncertainty.std.m_as(ACC) == 0
    assert zero.direction is None and zero.norm_difference.nominal.m_as(ACC) == 0
    assert singular.norm_status == "singular norm" and singular.norm_difference is None
    np.testing.assert_array_equal(singular.direction.nominal.magnitude, [1, 0, 0])
    assert missing.missing and missing.direction is missing.norm_difference is None


def test_reject_mismatches_and_missing_orientation():
    s = sites()
    rows = [(exact(0), exact(0), exact(1))] * 4
    p = vector(s, rows, "NED", [False] * 4)
    n = vector(s, rows, "NED", [False] * 4)
    with pytest.raises(ValueError):
        _reference_vectors(p, n)
    with pytest.raises(ValueError):
        _reference_vectors(
            p,
            n,
            physical_pole_longitudes={"wrong": 0 * u.deg},
            normal_pole_longitudes={"p": 0 * u.deg},
        )
    wrong = FieldSites({"a": s.points["p"]})
    with pytest.raises(ValueError, match="identities"):
        _reference_vectors(p, vector(wrong, rows[:1], "F", [False]))
    # Cartesian vectors may be compared without a polar meridian.
    c = vector(s, rows, "F", [False] * 4)
    a = _reference_vectors(c, c)
    assert all(
        r.direction is None and r.norm_difference.nominal.magnitude == 0 for r in a.rows
    )


def test_local_orientation_coordinate_response():
    # At equator X axis, down vector (-1,0,0); moving the site east by dy
    # changes the local down vector by (0,-dy/R,0). The nominal residual
    # is zero but signed coordinate response must remain, not be discarded.
    ellipsoid = Ellipsoid("Sphere", "Earth", 2 * u.m, 0)
    xyz = Quantity([2, 0, 0] * u.m, uncertainty=[0, 0.1, 0])
    position = Position(xyz, ellipsoid, "F", Epoch(2451545, scale="tt"))
    s = FieldSites({"a": Site("station", position)})
    physical = vector(s, [(exact(0), exact(0), exact(1))], "NED", [False])
    normal = vector(s, [(exact(-1), exact(0), exact(0))], "F", [False])
    out = _reference_vectors(physical, normal)
    assert out.rows[0].direction is None
    assert out.rows[0].norm_difference.nominal.magnitude == 0
    y = out.vector_residual.components[1].values
    assert y.nominal.magnitude[0] == 0
    assert y.uncertainty.std.m_as(ACC)[0] == pytest.approx(0.05, abs=1e-14, rel=0)
    # Reusing the very same coordinate and local vector cancels its source.
    shared = _reference_vectors(physical, physical)
    assert shared.vector_residual.components[1].values.uncertainty.std.magnitude[0] == 0


def test_ambiguous_cartesian_frame_name():
    e = Ellipsoid("Sphere", "Earth", 2 * u.m, 0)
    p = Position([2, 0, 0] * u.m, e, "NED", Epoch(2451545, scale="tt"))
    s = FieldSites({"x": Site("point", p)})
    v = vector(s, [[exact(1), exact(0), exact(0)]], "NED", [False])
    with pytest.raises(ValueError, match="ambiguous"):
        _reference_vectors(v, v)


def test_common_support_keeps_identity_for_subsequent_site_comparisons():
    s = sites()
    v = vector(s, [[exact(1), exact(0), exact(0)]] * 4, "F", [False] * 4)
    comparison = _reference_vectors(v, v)
    assert comparison.physical_cartesian.sites is s
    assert comparison.normal_cartesian.sites is s
    assert comparison.vector_residual.sites is s
