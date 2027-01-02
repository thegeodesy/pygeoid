"""Geometric finite and separate linear deflections on labelled supports."""

import math

import numpy as np
import pytest
from thegeodesy import gravity, u
from thegeodesy.data import ObservationVector
from thegeodesy.fields import FieldSites, VectorSamples
from thegeodesy.geometry import Ellipsoid, Site, paired_sites
from thegeodesy.metrology import Quantity
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch

from pygeoid.models import GlobalGravityModel

ACC = u.m / u.s**2
HAS_FINITE = hasattr(gravity, "finite_deflection")
finite = pytest.mark.skipif(
    not HAS_FINITE, reason="requires released thegeodesy 0.0.22"
)


def evaluation(omega=None, flattening=0):
    sphere = Ellipsoid("sphere", "Earth", 2 * u.m, flattening)
    ids = ("visit-2", "visit-1", "pole", "zero", "masked")
    points = paired_sites(
        ids,
        [0, 0, 90, 35, 0] * u.deg,
        [0, 0, 90, 30, 0] * u.deg,
        [1, 1, 0, 1, 0] * u.m,
        ellipsoid=sphere,
        frame="F",
        epoch=Epoch(2451545, scale="tt"),
    )
    sites = FieldSites(
        {key: Site("same pier", p.position) for key, p in zip(ids, points, strict=True)}
    )
    model = GlobalGravityModel(
        name="test",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics([1], [0]),
    )
    return model.evaluate_sites(
        sites,
        omega=omega,
        tide_system="zero-tide",
        mask=[False, False, False, False, True],
        pole_longitudes={"pole": 90 * u.deg},
    )


def vector(result, components, frame):
    q = tuple(
        x if isinstance(x, Quantity) else Quantity.exact(np.asarray(x) * ACC)
        for x in components
    )
    return VectorSamples(
        result.sites,
        tuple(ObservationVector(result.ids, x, result.mask) for x in q),
        frame,
    )


def test_minimum_guard():
    result = evaluation()
    normal = vector(result, [[-1] * 5, [0] * 5, [0] * 5], "F")
    if not HAS_FINITE:
        with pytest.raises(NotImplementedError, match="0.0.22"):
            result.deflection(normal_acceleration=normal)
    else:
        assert len(result.deflection(normal_acceleration=normal)) == len(result.ids)


@finite
def test_known_finite_tilts_and_repeat_labels():
    result = evaluation()
    # At equator lon=0: N=z, E=y, D=-x. At north pole lon=90:
    # N=-y, E=-x, D=-z. Both normal examples are inward.
    normal = vector(result, [[-12, -12, 0, -1, -1], [0] * 5, [0, 0, -12, 0, 0]], "F")
    total = vector(
        result, [[-3, 3, -3, 0, 0], [4, -4, 4, 0, 0], [12] * 3 + [0, 12]], "NED"
    )
    result = result._replace(total_acceleration=total)
    rad = result.deflection(normal_acceleration=normal)
    arc = result.deflection(normal_acceleration=normal, angular_unit=u.arcsecond)
    assert [row.id for row in rad] == list(result.ids)
    assert len({p.id for p in result.sites.points.values()}) == 1
    assert rad[0].frame.origin.geodetic.height.nominal.m_as(u.m) == pytest.approx(1)
    assert rad[2].frame.pole_longitude.m_as(u.deg) == pytest.approx(90)
    # A few matrix products and atan2 in binary64 at order-one angles.
    for i, sign in enumerate((1, -1, 1)):
        expected = (
            math.atan(5 / 12),
            sign * math.atan(3 / 12),
            -sign * math.atan(4 / 12),
        )
        for actual, converted, want in zip(
            (rad[i].angle, rad[i].north, rad[i].east),
            (arc[i].angle, arc[i].north, arc[i].east),
            expected,
            strict=True,
        ):
            assert actual.nominal.m_as(u.rad) == pytest.approx(want, abs=3e-15, rel=0)
            assert converted.nominal.m_as(u.arcsecond) == pytest.approx(
                want * 180 * 3600 / math.pi, abs=1e-9, rel=0
            )
            assert actual.measured.uncertainty.std.magnitude == 0
    assert rad[0].linear.north.m_as(u.rad) == 0.25
    assert rad[0].linear.north != rad[0].north.nominal
    assert not rad[3].missing and rad[3].angle is None
    assert rad[4].missing and rad[4].angle is None


@finite
def test_oblique_reference_and_undefined_projection():
    result = evaluation()
    # At lon=0, lat=0, normal body (-4, 0, -3) has NED (-3,0,4).
    normal = vector(result, [[-4] * 5, [0] * 5, [-3] * 5], "F")
    actual = vector(result, [[-6, 0, 0, 0, 0], [0, 2, 0, 0, 0], [8, 0, 1, 1, 1]], "NED")
    out = result._replace(total_acceleration=actual).deflection(
        normal_acceleration=normal
    )
    assert out[0].angle.nominal.m_as(u.rad) == pytest.approx(0, abs=2e-15)
    assert out[0].north.nominal.m_as(u.rad) == pytest.approx(0, abs=2e-15)
    # Due east gravity vector has no projected north/up direction, but
    # the full separation from the north/up reference is pi/2.
    assert out[1].angle.nominal.m_as(u.rad) == pytest.approx(math.pi / 2, abs=2e-15)
    assert out[1].north is None
    assert out[1].east.nominal.m_as(u.rad) == pytest.approx(-math.pi / 2, abs=2e-15)
    assert out[1].linear is None


@finite
def test_measured_response_and_shared_scale():
    result = evaluation()
    # The same independent source drives gravity and normal in common;
    # changing both magnitudes together has no effect on finite angles.
    shared = Quantity(1 * u.dimensionless, uncertainty=0.02)
    h = Quantity(-3 * ACC, uncertainty=0.01)
    horizontal = Quantity.stack([h * shared, *([Quantity.exact(-3 * ACC)] * 4)])
    down = Quantity.stack([12 * ACC * shared, *([Quantity.exact(12 * ACC)] * 4)])
    actual = vector(result, [horizontal, [0] * 5, down], "NED")
    normal = vector(
        result,
        [
            Quantity.stack([-12 * ACC * shared, *([Quantity.exact(-12 * ACC)] * 4)]),
            [0] * 5,
            [0] * 5,
        ],
        "F",
    )
    row = result._replace(total_acceleration=actual).deflection(
        normal_acceleration=normal
    )[0]
    # Independent two-sided perturbation of h; 1e-4 acceleration step.
    eps = 1e-4
    derivative = (math.atan2(3 - eps, 12) - math.atan2(3 + eps, 12)) / (2 * eps)
    want = derivative * 0.01
    response = row.north.measured.responses
    assert np.max(np.abs(response[next(iter(shared.responses))].toarray())) < 1e-17
    np.testing.assert_allclose(
        response[next(iter(h.responses))].toarray(), [[want]], atol=2e-12, rtol=0
    )
    assert row.angle.measured.uncertainty.std.m_as(u.rad) == pytest.approx(
        abs(want), abs=2e-12, rel=0
    )
    # At exact alignment the nominal value survives but its general
    # unsigned differential is not unique for an uncertain vector.
    aligned = vector(
        result,
        [Quantity(np.zeros(5) * ACC, uncertainty=0.01), [0] * 5, [12] * 5],
        "NED",
    )
    zero = result._replace(total_acceleration=aligned).deflection(
        normal_acceleration=normal
    )[0]
    assert zero.angle.nominal.m_as(u.rad) == 0
    assert zero.angle.measured is None
    assert zero.north.measured is not None


@finite
def test_rotating_monopole_and_incompatible_basis():
    result = evaluation(omega=0.1 * u.rad / u.s)
    # At equator r=3 and at pole rotation affects magnitude only.
    # At 35 degrees: normal is radial, spin has south component.
    r = 3.0
    phi, lam = math.radians(35), math.radians(30)
    normal = vector(
        result,
        [
            [-1, -1, 0, -math.cos(phi) * math.cos(lam), -1],
            [0, 0, 0, -math.cos(phi) * math.sin(lam), 0],
            [0, 0, -1, -math.sin(phi), 0],
        ],
        "F",
    )
    out = result.deflection(normal_acceleration=normal)
    expected = math.atan2(
        0.1**2 * r * math.cos(phi) * math.sin(phi),
        4 / r**2 - 0.1**2 * r * math.cos(phi) ** 2,
    )
    assert out[3].north.nominal.m_as(u.rad) == pytest.approx(expected, abs=3e-15, rel=0)
    assert out[3].angle.nominal.m_as(u.rad) == pytest.approx(expected, abs=3e-15, rel=0)
    assert out[3].east.nominal.m_as(u.rad) == pytest.approx(0, abs=3e-15, rel=0)
    assert out[0].angle.nominal.m_as(u.rad) == pytest.approx(0, abs=3e-15, rel=0)

    for invalid in (
        vector(result, [[-1] * 5, [0] * 5, [0] * 5], "NED"),
        vector(evaluation(), [[-1] * 5, [0] * 5, [0] * 5], "F"),
    ):
        with pytest.raises(ValueError, match="matching sites"):
            result.deflection(normal_acceleration=invalid)
    with pytest.raises(ValueError, match="radians"):
        result.deflection(normal_acceleration=normal, angular_unit=u.deg)


@finite
def test_geodetic_planes_and_zero_normal():
    result = evaluation(flattening=0.1)
    # On the oblate ellipsoid the geocentric and geodetic normals differ.
    # Independently construct an inward *geodetic* normal at the 35° site.
    phi, lam = math.radians(35), math.radians(30)
    normal = vector(
        result,
        [
            [-1, -1, 0, -math.cos(phi) * math.cos(lam), 0],
            [0, 0, 0, -math.cos(phi) * math.sin(lam), 0],
            [0, 0, 0, -math.sin(phi), 0],
        ],
        "F",
    )
    actual = vector(result, [[0, 0, 0, -3, 0], [0, 0, 0, 4, 0], [12] * 5], "NED")
    out = result._replace(total_acceleration=actual).deflection(
        normal_acceleration=normal
    )
    assert out[2].angle is None and not out[2].missing
    assert out[3].north.nominal.m_as(u.rad) == pytest.approx(
        math.atan(3 / 12), abs=3e-15, rel=0
    )
    assert out[3].east.nominal.m_as(u.rad) == pytest.approx(
        -math.atan(4 / 12), abs=3e-15, rel=0
    )
    with pytest.raises(ValueError, match="physical acceleration"):
        result.deflection(
            normal_acceleration=vector(
                result, [Quantity.exact(np.zeros(5) * ACC * u.rad)] * 3, "F"
            )
        )


@finite
def test_opposite_projected_vertical_has_no_unique_signed_response():
    result = evaluation()
    normal = vector(result, [[-1] * 5, [0] * 5, [0] * 5], "F")
    actual = vector(
        result,
        [Quantity(np.zeros(5) * ACC, uncertainty=0.01), [1] * 5, [-1] * 5],
        "NED",
    )
    result = result._replace(total_acceleration=actual)
    first = result.deflection(normal_acceleration=normal)[0]
    assert first.north.nominal.m_as(u.rad) == math.pi
    assert first.north.measured is None
    assert first.east.measured is not None and first.angle.measured is not None
