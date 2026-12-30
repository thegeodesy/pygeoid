"""Offline geometric tides with synthetic Earth orientation."""

from dataclasses import replace

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.celestial import body_positions
from thegeodesy.data import IERSTable, ObservationVector
from thegeodesy.fields import FieldSites
from thegeodesy.geometry import Ellipsoid, Position, Site
from thegeodesy.metrology import Quantity
from thegeodesy.referencing import EarthOrientation, Epoch

from pygeoid.reductions import TideReduction, tide_reduction

EARTH = Ellipsoid("sphere", "Earth", 6371 * u.km, 0)
LEAP = Epoch.from_iso("2016-12-31T23:59:60.123456789", scale="utc")
NEXT = Epoch.from_mjd(57754.25, scale="utc").to_scale("tai")
IDS = ("b", "a")
G = ObservationVector(IDS, Quantity.exact([980000, 981000] * u.mGal), [False, True])


@pytest.fixture
def model():
    flags = ["B"] * 3
    table = IERSTable(
        "IERS B",
        "synthetic",
        "0" * 64,
        [57753, 57754, 57755],
        [0.1] * 3,
        [0.2] * 3,
        [-0.4, 0.6, 0.6],
        flags,
        flags,
    )
    return dict(
        ephemeris="erfa",
        ut1=EarthOrientation(table),
        pole=EarthOrientation(table, component="pole"),
    )


def sites(xyz=(6371, 0, 0) * u.km, times=(LEAP, NEXT), frame="ITRS", earth=EARTH):
    return FieldSites(
        {
            key: Site("pier", Position(xyz, earth, frame, t))
            for key, t in zip(IDS, times, strict=True)
        }
    )


def reference(points, model):
    # Project the Cartesian differential attraction onto the inward radial
    # unit vector. Share body_positions, evaluating each original epoch separately.
    gm = {"moon": 4.902800118e12, "sun": 1.32712440041279419e20}
    expected = []
    for site in points.points.values():
        p = site.position
        x = p.xyz.nominal.m_as(u.m)
        vectors = body_positions(p.epoch, tuple(gm), frame="terrestrial", **model)
        acceleration = np.zeros(3)
        for name, vector in vectors.vectors.items():
            d = vector.m_as(u.m)
            distance = np.linalg.norm(d)
            n = d / distance
            acceleration += gm[name] * (3 * n * (n @ x) - x) / distance**3
        expected.append(-1.1563 * (acceleration @ x) / np.linalg.norm(x))
    return np.array(expected)


def test_geometric_tide_against_de440s_at_leap_second():
    days = [57753, 57754, 57755]
    x, y = [0.1] * 3, [0.3] * 3
    dut1 = [-0.409, 0.590, 0.589]
    table = IERSTable(
        "IERS B", "synthetic", "0" * 64, days, x, y, dut1, ["B"] * 3, ["B"] * 3
    )
    stamp = "2016-12-31T23:59:60"
    point = Position.from_spherical(
        39.5 * u.deg,
        -105 * u.deg,
        6371 * u.km,
        ellipsoid=EARTH,
        frame="ITRS",
        epoch=Epoch.from_iso(stamp, scale="utc"),
    )
    points = FieldSites({"visit": Site("pier", point)})
    rows = ObservationVector(points.ids, Quantity.exact([0] * u.uGal))

    reduction = tide_reduction(
        rows,
        points,
        ephemeris="erfa",
        ut1=EarthOrientation(table),
        pole=EarthOrientation(table, component="pole"),
    )
    geometric = reduction.source_effect.values.nominal.m_as(u.uGal)[0]

    # Independent geometric control at this instant. JPL DE440s Moon and
    # Sun vectors from thegeodesy 0.0.19 (tests/test_body_positions.py),
    # rotated with ERFA c2t06a, then projected as GM*r*(1-3*cos²)/d³
    # with factor 1.1563. Allow 0.006 microgal for the change of ephemeris.
    # Here the lunar distance differs by 1.08 km or less and the cosine
    # by < 1.2e-5. The 60.3 microgal scale times 6*(|dd|/d + |dcos|)
    # bounds their combined effect. The solar difference is < 2e-6 microgal.
    np.testing.assert_allclose(geometric, 64.0691598, rtol=0, atol=0.006)


def test_transfer(model):
    source = sites()
    target = sites([0, 0, 6370] * u.km, (NEXT, LEAP.to_scale("tt")))
    out = tide_reduction(G, source, target=target, **model)

    assert isinstance(out, TideReduction)
    assert out.source is source and out.target is target
    assert out.source_positions.ut1 is model["ut1"]
    assert out.target_positions.pole is model["pole"]
    assert (out.source_positions.epochs[0] - LEAP.to_scale("tt")).nanoseconds == 0
    assert out.already_applied is None
    a, b = reference(source, model), reference(target, model)
    for rows, expected in [
        (out.source_effect, a),
        (out.target_effect, b),
        (out.signed_term, b - a),
    ]:
        assert rows.ids == IDS and rows.mask == G.mask
        assert rows.values.nominal.units == u.mGal
        # Allow round-off in time-scale conversion and projection at
        # micro-m/s² scale, well below the effect of rounding a JD to float.
        np.testing.assert_allclose(
            rows.values.nominal.m_as(u.m / u.s**2), expected, atol=1e-19, rtol=0
        )
    np.testing.assert_allclose(
        out.result.values.nominal.magnitude,
        G.values.nominal.magnitude + (b - a) * 1e5,
        rtol=0,
        atol=np.spacing(981000.0),
    )

    removed = tide_reduction(G, source, **model)
    restored = tide_reduction(
        removed.result,
        source,
        target=target,
        already_applied=removed.signed_term,
        **model,
    )
    # The source tide has already gone. Only the target tide remains to add.
    np.testing.assert_allclose(
        restored.signed_term.values.nominal.m_as(u.m / u.s**2), b, atol=1e-19, rtol=0
    )


def test_signs_and_radius_response(model):
    moon = body_positions(LEAP, "moon", frame="terrestrial", **model)
    d = moon.vectors["moon"].m_as(u.m)
    axis = d / np.linalg.norm(d)
    transverse = np.cross(axis, [0, 0, 1])
    transverse /= np.linalg.norm(transverse)
    radius = 6371000.0
    # At conjunction and quadrature the eigenvalues are +2 and -1
    # outwards. An uncertain radial shift scales the inward effect linearly.
    for direction, coefficient in [(axis, -2), (transverse, 1)]:
        xyz = Quantity(
            direction * radius * u.m, covariance=np.outer(direction, direction)
        )
        out = tide_reduction(
            G, sites(xyz, (LEAP, LEAP)), bodies="Moon", gravimetric_factor=1, **model
        )
        effect = out.source_effect.values.to(u.m / u.s**2)
        slope = coefficient * 4.902800118e12 / np.linalg.norm(d) ** 3
        # A few dozen rounded operations for projection and covariance.
        np.testing.assert_allclose(effect.nominal.magnitude, slope * radius, rtol=2e-14)
        np.testing.assert_allclose(
            effect.covariance(effect).magnitude, np.full((2, 2), slope**2), rtol=5e-14
        )


def test_transverse_position_response(model):
    xyz = Quantity([6371000, 0, 0] * u.m, uncertainty=1)
    points = sites(xyz)
    out = tide_reduction(G, points, bodies="moon", gravimetric_factor=1, **model)

    # Differentiate GM*(r - 3*(n·x)²/r)/d³ at x = (r, 0, 0).
    # The cross-covariance with independent 1 m errors retains each
    # derivative's sign, including the two transverse components.
    d = out.source_positions.vectors["moon"].m_as(u.m)
    distance = np.linalg.norm(d, axis=1)
    nx, ny, nz = (d / distance[:, None]).T
    derivative = np.column_stack((1 - 3 * nx**2, -6 * nx * ny, -6 * nx * nz))
    scale = 4.902800118e12 / distance**3
    cross = out.source_effect.values.covariance(xyz).m_as(u.m**2 / u.s**2)
    # Allow rounding in the projection, radius derivative and two conversions.
    np.testing.assert_allclose(cross / scale[:, None], derivative, atol=2e-14, rtol=0)


def test_removal_and_prior_corrections(model):
    points = sites()
    raw = tide_reduction(G, points, **model)
    assert raw.target_effect is None and raw.target_positions is None
    assert raw.result.mask == G.mask
    np.testing.assert_array_equal(
        raw.signed_term.values.nominal.magnitude,
        -raw.source_effect.values.nominal.magnitude,
    )
    done = tide_reduction(raw.result, points, already_applied=raw.signed_term, **model)
    np.testing.assert_array_equal(
        done.result.values.nominal.m_as(u.mGal), raw.result.values.nominal.magnitude
    )
    np.testing.assert_array_equal(done.signed_term.values.nominal.magnitude, [0, 0])

    prior = replace(G, values=Quantity([2, -3] * u.uGal, uncertainty=0.5))
    delivered = replace(G, values=G.values + prior.values)
    partial = tide_reduction(delivered, points, already_applied=prior, **model)
    assert partial.already_applied is prior
    # Two additions of small terms to a large reading can round differently.
    np.testing.assert_allclose(
        partial.result.values.nominal.magnitude,
        raw.result.values.nominal.magnitude,
        atol=2 * np.spacing(981000.0),
        rtol=0,
    )
    np.testing.assert_array_equal(
        partial.result.values.uncertainty.std.magnitude, [0, 0]
    )
    np.testing.assert_allclose(
        partial.signed_term.values.uncertainty.std.m_as(u.uGal), 0.5, rtol=2e-15
    )


def test_cancellation_after_display_unit_change(model):
    prior = replace(G, values=Quantity([1, 2] * u.nm / u.s**2, name="prior"))
    reading = G.values.to(u.uGal) + prior.values
    delivered = replace(G, values=reading.to(u.mGal))
    corrected = tide_reduction(delivered, sites(), already_applied=prior, **model)
    assert corrected.result.values.nominal.units == u.mGal
    assert not corrected.result.values.uncertainty.missing

    points = sites(Quantity([6371, 0, 0] * u.km, name="position"))
    removed = tide_reduction(G, points, **model)
    shown = replace(removed.result, values=removed.result.values.to(u.uGal))
    unchanged = tide_reduction(
        shown, points, already_applied=removed.signed_term, **model
    )
    assert unchanged.signed_term.values.nominal.units == u.uGal
    assert not unchanged.signed_term.values.uncertainty.missing
    np.testing.assert_array_equal(
        unchanged.signed_term.values.nominal.magnitude, [0, 0]
    )
    assert unchanged.result.values.uncertainty.missing == ("position",)
    residual = unchanged.source_effect.values + removed.signed_term.values.to(u.uGal)
    assert not residual.uncertainty.missing
    np.testing.assert_array_equal(residual.nominal.magnitude, [0, 0])


def test_unknown_position_uncertainty(model):
    points = sites(Quantity([6371, 0, 0] * u.km, name="survey"))
    out = tide_reduction(G, points, **model)
    assert out.result.values.uncertainty.missing == ("survey",)
    same = tide_reduction(G, points, target=points, **model)
    assert not same.result.values.uncertainty.missing


def test_alignment_and_units(model):
    source = sites()
    shuffled = FieldSites(dict(reversed(source.points.items())))
    length = replace(G, values=Quantity.exact([1, 2] * u.m))
    with pytest.raises(TypeError, match="ObservationVector"):
        tide_reduction(G.values, source, **model)
    with pytest.raises(TypeError, match="FieldSites"):
        tide_reduction(G, source.points, **model)
    with pytest.raises(ValueError, match="IDs"):
        tide_reduction(G, shuffled, **model)
    with pytest.raises(ValueError, match="IDs"):
        tide_reduction(G, source, target=shuffled, **model)
    with pytest.raises(ValueError, match="acceleration"):
        tide_reduction(length, source, **model)
    for prior in [G.with_mask(None), replace(G, ids=IDS[::-1]), length]:
        with pytest.raises(ValueError, match="mask|acceleration"):
            tide_reduction(G, source, already_applied=prior, **model)


def test_frame_and_coverage(model):
    for points in [
        sites(frame="GCRS"),
        sites(earth=Ellipsoid("other", "Mars", 3390 * u.km, 0)),
    ]:
        with pytest.raises(ValueError, match="Earth sites"):
            tide_reduction(G, points, **model)
    # Coverage is required even for the masked target row.
    target = sites(times=(NEXT, Epoch.from_mjd(57756, scale="utc")))
    with pytest.raises(ValueError, match="coverage"):
        tide_reduction(G, sites(), target=target, **model)
    # A lunar expansion about the Earth does not converge beyond the Moon.
    distant = sites([500000, 0, 0] * u.km)
    with pytest.raises(ValueError, match="distance to moon"):
        tide_reduction(G, sites(), target=distant, **model)


@pytest.mark.parametrize("factor", [np.uint8(1), np.int8(70)])
def test_integer_factor_and_planetary_system(model, factor):
    points = sites()
    out = tide_reduction(G, points, bodies="Mars", gravimetric_factor=factor, **model)
    # Park et al. (2021), Table 2, Mars system GM in km³/s².
    d = out.source_positions.vectors["mars"].m_as(u.km)
    distance = np.linalg.norm(d, axis=1)
    direct = 42828.375816 * 6371 * (1 - 3 * (d[:, 0] / distance) ** 2) / distance**3
    # Compare the projected tide to a few dozen floating-point operations.
    np.testing.assert_allclose(
        out.source_effect.values.nominal.m_as(u.km / u.s**2),
        float(factor) * direct,
        rtol=5e-14,
        atol=0,
    )


@pytest.mark.parametrize(
    "factor", [True, 0, np.nan, Quantity(1 * u.dimensionless, uncertainty=0.1)]
)
def test_invalid_factor(model, factor):
    with pytest.raises(ValueError, match="factor"):
        tide_reduction(G, sites(), gravimetric_factor=factor, **model)
