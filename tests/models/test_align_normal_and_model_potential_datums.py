from dataclasses import replace
from fractions import Fraction
from math import atan, cos, sin, sqrt

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.fields import FieldSites, ScalarSamples
from thegeodesy.geometry import Ellipsoid, Position, Site, paired_sites
from thegeodesy.gravity import LevelEllipsoid
from thegeodesy.metrology import Quantity, Source
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch

from pygeoid.models import GlobalGravityModel, GravityReference
from pygeoid.models._normal_difference import _normal_difference

POT = u.m**2 / u.s**2
GM = u.m**3 / u.s**2
EPOCH = Epoch(2451545, scale="tt")


def reference(surface, *, gm=4, omega=0, u0=2.5, epoch=EPOCH):
    field = LevelEllipsoid(surface, gm * GM, omega * u.rad / u.s)
    return GravityReference(
        field,
        radius=3 * u.m,
        u0=u0 * POT,
        epoch=epoch,
        tide_system="zero-tide",
        datum="D",
        provenance="synthetic",
    )


def sites(surface, *, heights=None, epoch=EPOCH):
    if heights is None:
        heights = [0, 2] * u.m
    points = paired_sites(
        ["same", "same"],
        [0, 0] * u.deg,
        [0, 90] * u.deg,
        heights,
        ellipsoid=surface,
        frame="F",
        epoch=epoch,
    )
    return FieldSites(dict(zip(("second", "first"), points, strict=True)))


def evaluated(support, *, gm=6, omega=None, mask=(False, False)):
    model = GlobalGravityModel(
        name="Control",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=gm * GM,
        radius=5 * u.m,
        coefficients=Harmonics([1], [0]),
    )
    return model.evaluate_sites(
        support, tide_system="zero-tide", pole_longitudes={}, mask=mask, omega=omega
    )


def result(evaluation, ref, **opts):
    return _normal_difference(
        evaluation,
        ref,
        **(
            dict(include_zero_degree=True, include_datum=True, datum="D", w0=3.5 * POT)
            | opts
        ),
    )


def numbers(rows):
    return rows.values.nominal.m_as(POT)


def test_residual_monopole_and_datum_each_at_most_once():
    e = Ellipsoid("S", "Earth", 2 * u.m, 0)
    ref = reference(e)
    out = evaluated(sites(e), mask=(False, True))
    r = result(out, ref)
    assert r.total.ids == ("second", "first")
    assert r.total.mask == (False, True)
    assert r.reference.radius != out.model.radius  # not a point radius
    # U0=2.5 differs from native surface potential 2.0, but must not
    # shift the physical normal field. Datum U0-W0=-1 is added once.
    np.testing.assert_array_equal(numbers(r.model_potential), [3, 1.5])
    np.testing.assert_array_equal(numbers(r.normal_potential), [2, 1])
    np.testing.assert_array_equal(numbers(r.raw), [1, 0.5])
    np.testing.assert_array_equal(numbers(r.degree_zero), [1, 0.5])
    np.testing.assert_array_equal(numbers(r.disturbing), [1, 0.5])
    np.testing.assert_array_equal(numbers(r.datum), [-1, -1])
    np.testing.assert_array_equal(numbers(r.total), [0, -0.5])
    for keep_zero, keep_datum in [(True, False), (False, True), (False, False)]:
        selected = result(
            out,
            ref,
            include_zero_degree=keep_zero,
            include_datum=keep_datum,
            w0=3.5 * POT if keep_datum else None,
        )
        expected = np.array([1, 0.5]) if keep_zero else np.zeros(2)
        if keep_datum:
            expected -= 1
        np.testing.assert_array_equal(numbers(selected.total), expected)
    same = result(evaluated(sites(e), gm=4), ref, include_datum=False, w0=None)
    np.testing.assert_array_equal(numbers(same.total), [0, 0])
    np.testing.assert_array_equal(numbers(same.degree_zero), [0, 0])


def test_oblate_actual_geodetic_height_and_rotation():
    a, f, h = 10, 0.2, 1
    gm, w = 300, 0.1
    phi, longitude = np.deg2rad([45, 30])
    surface = Ellipsoid("O", "Earth", a * u.m, f)
    ref = reference(surface, gm=gm, omega=w, u0=10)
    points = paired_sites(
        ["point"],
        [phi] * u.rad,
        [longitude] * u.rad,
        [h] * u.m,
        ellipsoid=surface,
        frame="F",
        epoch=EPOCH,
    )
    support = FieldSites({"p": points[0]})
    ev = evaluated(support, gm=320, omega=w * u.rad / u.s, mask=(False,))
    out = result(ev, ref, include_datum=False, w0=None)
    # Independently compute the Cartesian position and closed confocal
    # normal potential (NIMA TR8350.2, section 4). The reduced latitude
    # beta and confocal semi-minor axis v are not phi and a+h.
    e2 = f * (2 - f)
    E = a * sqrt(e2)
    b = a * (1 - f)
    N = a / sqrt(1 - e2 * sin(phi) ** 2)
    rho, z = (N + h) * cos(phi), (N * (1 - e2) + h) * sin(phi)
    radius = sqrt(rho * rho + z * z)
    difference = radius**2 - E**2
    v = sqrt((difference + sqrt(difference**2 + 4 * E**2 * z**2)) / 2)
    sin_beta = z / v

    def q(t):
        return 0.5 * ((1 + 3 / t**2) * atan(t) - 3 / t)

    spin = w * w * rho * rho / 2
    normal = (
        gm / E * atan(E / v)
        + (w * w * a * a / 2) * q(E / v) / q(E / b) * (sin_beta**2 - 1 / 3)
        + spin
    )
    model = 320 / radius + spin
    assert abs(radius - (a + h)) > 0.5
    assert abs(v - (a + h)) > 0.5
    assert numbers(out.normal_potential)[0] == pytest.approx(normal, abs=3e-13, rel=0)
    assert numbers(out.model_potential)[0] == pytest.approx(model, abs=3e-13, rel=0)
    assert numbers(out.raw)[0] == pytest.approx(model - normal, abs=3e-13, rel=0)
    assert numbers(out.degree_zero)[0] == pytest.approx(20 / radius, abs=2e-14, rel=0)
    assert abs(numbers(out.model_potential)[0] - 320 / (a + h)) > 1
    excluded = result(ev, ref, include_zero_degree=False, include_datum=False, w0=None)
    assert numbers(excluded.total)[0] == pytest.approx(
        model - normal - 20 / radius, abs=3e-13, rel=0
    )

    # Same identifier and scalar h but incorrectly treated as centre radius
    # (a+h) and geocentric latitude: reject mismatched physical supports.
    wrong = Position.from_spherical(
        phi * u.rad,
        longitude * u.rad,
        (a + h) * u.m,
        ellipsoid=surface,
        frame="F",
        epoch=EPOCH,
    )
    fake = ScalarSamples(
        FieldSites({"p": Site("point", wrong)}),
        ObservationVector(("p",), Quantity.exact([normal] * POT)),
    )
    with pytest.raises(ValueError, match="support"):
        result(ev, ref, normal=fake, include_datum=False, w0=None)


def test_supplied_normal_labels_shared_uncertainty_and_masks():
    e = Ellipsoid("S", "Earth", 2 * u.m, 0)
    datum = Source("datum W0", True)
    height = Source("shared height", False)
    heights = Quantity.from_responses([0, 2] * u.m, {height: [[1], [1]]})
    support = sites(e, heights=heights)
    out = evaluated(support, gm=4)
    ref = reference(e)
    with pytest.raises(ValueError, match="measured normal"):
        result(out, ref, include_datum=False, w0=None)
    # In this known equal monopole field the same measured prediction
    # legitimately gives U(P); reverse reference IDs and exclude one.
    reverse_ids = out.ids[::-1]
    values = out.gravitational_potential.take(reverse_ids)
    normal = ScalarSamples(
        FieldSites({k: support.points[k] for k in reverse_ids}),
        replace(values, mask=(True, False)),
    )
    w0 = Quantity.from_responses(3.5 * POT, {datum: [[0.25]]})
    r = result(out, ref, normal=normal, w0=w0)
    assert r.raw.ids == out.ids
    assert r.raw.mask == (False, True)
    np.testing.assert_array_equal(numbers(r.raw), [0, 0])
    np.testing.assert_array_equal(numbers(r.total), [-1, -1])
    # Shared unresolved site effects cancel exactly; datum remains a
    # signed shared contribution to both rows, not independent errors.
    assert r.total.values.responses[height].nnz == 0
    np.testing.assert_array_equal(
        r.total.values.responses[datum].toarray(), [[-0.25], [-0.25]]
    )
    np.testing.assert_array_equal(
        r.total.values.covariance(r.total.values).m_as(POT**2), np.full((2, 2), 0.25**2)
    )


def test_incompatible_reference_or_choice():
    surface = Ellipsoid("S", "Earth", 2 * u.m, 0)
    support = sites(surface)
    out = evaluated(support)
    ref = reference(surface)
    for changes in (
        {"include_zero_degree": 1},
        {"include_datum": 1},
        {"datum": "other"},
        {"include_datum": False},
        {"w0": None},
    ):
        with pytest.raises(ValueError):
            result(out, ref, **changes)
    with pytest.raises(ValueError, match="epoch"):
        result(out, reference(surface, epoch=Epoch(2451546, scale="tt")))
    with pytest.raises(ValueError, match="ellipsoid"):
        result(out, reference(Ellipsoid("different", "Earth", 3 * u.m, 0)))
    with pytest.raises(ValueError, match="rotation"):
        result(evaluated(support, omega=0.1 * u.rad / u.s), ref)
    wrong_epoch = sites(surface, epoch=Epoch(2451546, scale="tt"))
    with pytest.raises(ValueError, match="support"):
        result(
            out,
            ref,
            normal=ScalarSamples(
                wrong_epoch, ObservationVector(out.ids, Quantity.exact([2, 1] * POT))
            ),
        )
    excluded = GlobalGravityModel(
        name="Excluded",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=6 * GM,
        radius=2 * u.m,
        first_degree=1,
        coefficients=Harmonics([0, 1, 0], [0, 0, 0]),
    ).evaluate_sites(
        support, tide_system="zero-tide", mask=(False, False), pole_longitudes={}
    )
    with pytest.raises(ValueError, match="degree-zero"):
        result(excluded, ref)


def test_exact_spherical_cancellation_before_rounding():
    surface = Ellipsoid("Big sphere", "Earth", 6e6 * u.m, 0)
    support = FieldSites(
        {
            p.id: p
            for p in paired_sites(
                ["A", "B"],
                [35, 27] * u.deg,
                [19, -22] * u.deg,
                [1234, 2] * u.m,
                ellipsoid=surface,
                frame="F",
                epoch=EPOCH,
            )
        }
    )
    gm = 3.986e14
    ref = reference(surface, gm=gm)
    both = result(evaluated(support, gm=gm), ref, include_datum=False, w0=None)
    np.testing.assert_array_equal(numbers(both.total), [0, 0])
    # A binary64 product rounds onto the reference GM but the represented
    # factors have a nonzero exact residual. Recover it before division.
    c00 = np.nextafter(1.0, 2.0)
    gm_ref = gm * c00
    model = GlobalGravityModel(
        name="near cancellation",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=gm * GM,
        radius=6e6 * u.m,
        coefficients=Harmonics([c00], [0]),
    )
    out = model.evaluate_sites(
        support, tide_system="zero-tide", mask=(False, False), pole_longitudes={}
    )
    r = result(out, reference(surface, gm=gm_ref), include_datum=False, w0=None)
    expected = np.array(
        [
            float(
                (Fraction(gm) * Fraction(float(c00)) - Fraction(gm_ref))
                / Fraction(float(x))
            )
            for x in support.radii.nominal.m_as(u.m)
        ]
    )
    assert np.all(expected != 0)
    np.testing.assert_array_equal(numbers(r.total), expected)
    np.testing.assert_array_equal(numbers(r.degree_zero), expected)
    excluded = result(
        out,
        reference(surface, gm=gm_ref),
        include_zero_degree=False,
        include_datum=False,
        w0=None,
    )
    np.testing.assert_array_equal(numbers(excluded.total), [0, 0])
