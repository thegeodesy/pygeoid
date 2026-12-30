"""Independent controls for a static two-mode gravitational field."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.sparse import csr_matrix
from thegeodesy import analysis, u
from thegeodesy.data import ObservationVector
from thegeodesy.fields import FieldSites
from thegeodesy.geometry import Ellipsoid, Position, Site
from thegeodesy.metrology import Quantity, propagate
from thegeodesy.referencing import Epoch

from pygeoid.estimation import fit_two_mode_gravity
from pygeoid.models import GravityObservations, GravityRow

R = 6371000
K = 1e-8 * R
SURFACE = Ellipsoid("sphere", "Earth", R * u.m, 0)
T = Epoch.from_iso("2025-01-01", scale="utc")


def point(latitude, r=R, frame="F"):
    radius = r * u.m if isinstance(r, (int, float)) else r
    p = Position.from_spherical(
        latitude * u.deg, -106 * u.deg, radius, ellipsoid=SURFACE, frame=frame, epoch=T
    )
    return Site(str(latitude), p)


def observations(gravity=None, sites=None):
    if gravity is None:
        gravity = Quantity([-4, 2, 14] * u.uGal, uncertainty=1) + Quantity(
            0 * u.uGal, uncertainty=2
        )
    if sites is None:
        sites = FieldSites({"A": point(0), "B": point(30), "C": point(60)})
    rows = {k: GravityRow("absolute", (k,), (1,), (k,)) for k in sites.ids}
    return GravityObservations(
        sites,
        ObservationVector(sites.ids, gravity),
        rows,
        "zero tide",
        "residual",
        observable="inward-radial-gravity",
    )


def fit(data, background=0 * u.uGal):
    return fit_two_mode_gravity(
        data, body="Earth", radius=6371 * u.km, background=background
    )


def test_projected_covariance_and_holdout():
    data = observations()
    result = fit(data)
    beta = result.coefficients

    # p=(-1/2,-1/8,5/8) is orthogonal to the constant. The amplitude
    # uses weights p/(p.T p), with squared norm 32/21. The shared zero
    # survives only in the mean, giving variance 1/3 + 4.
    assert_allclose(beta.nominal.m_as(u.uGal), [4, 16], atol=2e-12, rtol=0)
    assert_allclose(
        beta.covariance(beta).m_as(u.uGal**2),
        np.diag([13 / 3, 32 / 21]),
        atol=2e-12,
        rtol=0,
    )
    assert_allclose(result.residuals.values.nominal.m_as(u.uGal), 0, atol=2e-12)
    assert result.chi_square < 1e-24

    sites = FieldSites(
        {"target": point(45), "C": point(60), "again": point(45), "A": point(0)}
    )
    prediction = result.predict(sites)
    assert prediction.inward.ids == prediction.potential.ids == sites.ids
    assert_allclose(
        prediction.inward.values.nominal.m_as(u.uGal),
        [8, 14, 8, -4],
        atol=2e-12,
        rtol=0,
    )
    g = prediction.inward.values[0]
    potential = prediction.potential.values[0]
    assert_allclose(
        potential.nominal.m_as(u.m**2 / u.s**2), K * (4 + 16 / 12), rtol=0, atol=2e-14
    )
    assert_allclose(g.covariance(g).m_as(u.uGal**2), 31 / 7, rtol=0, atol=2e-12)
    assert_allclose(
        potential.covariance(potential).m_as(u.m**4 / u.s**4),
        K * K * (13 / 3 + 2 / 189),
        rtol=0,
        atol=2e-14,
    )
    assert_allclose(
        g.covariance(potential).m_as(u.uGal * u.m**2 / u.s**2),
        K * (13 / 3 + 2 / 63),
        rtol=0,
        atol=2e-14,
    )
    single = result.predict(FieldSites({"one": point(45)}))
    assert_allclose(single.inward.values.nominal.m_as(u.uGal), [8], rtol=0, atol=2e-12)


def test_correlated_misfit_and_signed_residuals():
    # w = (2, -3, 1) is orthogonal to both columns of the surface
    # design. With C = diag(1, 4, 9) + 4·11ᵀ, the residual Cw adds
    # (2, -12, 9) µGal to the field, giving chi-square wᵀCw = 49.
    zero = Quantity(0 * u.uGal, uncertainty=2)
    data = observations(Quantity([-2, -10, 23] * u.uGal, uncertainty=[1, 2, 3]) + zero)

    result = fit(data)

    # Allow rounding in the spherical coordinates and the two-column solve.
    assert_allclose(
        result.coefficients.nominal.m_as(u.uGal), [4, 16], rtol=0, atol=2e-12
    )
    assert_allclose(result.chi_square, 49, rtol=0, atol=2e-12)
    assert result.residuals.ids == data.observations.ids
    residuals = result.residuals.values
    expected = np.array([2, -12, 9])
    assert_allclose(residuals.nominal.m_as(u.uGal), expected, rtol=0, atol=2e-12)
    # The rank-one residual map is (Cw) wᵀ / (wᵀCw).
    assert_allclose(
        residuals.covariance(data.observations.values).m_as(u.uGal**2),
        np.outer(expected, expected) / 49,
        rtol=0,
        atol=2e-12,
    )


def test_shared_adjustment_uses_background_reduced_gravity(monkeypatch):
    background = Quantity(1 * u.mGal, uncertainty=0.01)
    signal = Quantity([-4, 2, 14] * u.uGal, uncertainty=1)
    data = observations(signal + background)
    adjust = analysis.adjust_linear

    def shift(design, values, covariance, **kwargs):
        # A shared background cancels in both the values and the covariance.
        assert_allclose(values, [-4, 2, 14], rtol=0, atol=2e-12)
        assert_allclose(covariance, np.eye(3), rtol=0, atol=2e-14)
        return adjust(design, values + 3, covariance, **kwargs)

    monkeypatch.setattr(analysis, "adjust_linear", shift)
    result = fit(data, background)

    # A 3 µGal shift changes only the monopole at the common radius.
    assert_allclose(
        result.coefficients.nominal.m_as(u.uGal), [7, 16], rtol=0, atol=2e-12
    )


def test_potential_radial_derivative_and_pole():
    result = fit(observations())
    radius = 1.25 * R
    step = 10.0
    sites = FieldSites(
        {
            "north": point(90, radius),
            "inner": point(90, radius - step),
            "outer": point(90, radius + step),
            "south": point(-90, radius),
        }
    )
    out = result.predict(sites)
    g = out.inward.values.nominal.m_as(u.uGal)
    v = out.potential.values.nominal.m_as(u.m**2 / u.s**2)
    assert_allclose(g[[0, 3]], 4 * 0.8**2 + 16 * 0.8**4, rtol=0, atol=2e-12)
    # 10 m gives a relative step near 1e-6 and resolvable potential differences.
    assert_allclose((v[1] - v[2]) / (2 * step) * 1e8, g[0], rtol=2e-10)


def test_cartesian_responses_at_zonal_node_and_south_pole():
    def sites(shift):
        points = {"node": [1, -1, 1], "pole": [0, 0, -1]}
        return FieldSites(
            {
                key: Site(key, Position(shift + xyz * u.m * R, SURFACE, "F", T))
                for key, xyz in points.items()
            }
        )

    # Independent survey and target translations, each shared by both sites.
    survey = Quantity(np.zeros(3) * u.m, uncertainty=1)
    target = Quantity(np.zeros(3) * u.m, uncertainty=1)
    data = observations(Quantity([1, -6] * u.uGal, uncertainty=1), sites(survey))

    result = fit(data)
    beta = result.coefficients
    prediction = result.predict(sites(target))
    g, v = prediction.inward.values, prediction.potential.values

    # For X = x/R the radii are sqrt(3) and 1. The gravity rows give
    # c/3 = 1 and c + a = -6. At the node P₂ vanishes but its gradient
    # in X is (-1, 1, 2)/3. Differentiate g and T/R in µGal at fixed c, a.
    dg = np.array([[-1 / 3, 1 / 3, -4 / 3], [0, 0, -30]])
    t = 1 / (3 * np.sqrt(3))
    dv = np.array([[-2 * t, 2 * t, -5 * t], [0, 0, -6]])
    # At fixed readings the fitted amplitudes cancel the survey displacement.
    db = -np.linalg.solve([[1 / 3, 0], [1, 1]], dg)

    # Allow absolute roundoff in the two-row solve and harmonic sums on
    # scales of tens of µGal, including cancellation of the polar potential.
    unit = u.m**2 / u.s**2
    assert g.nominal.units == u.uGal
    assert v.nominal.units == unit
    assert_allclose(beta.nominal.m_as(u.uGal), [3, -9], rtol=0, atol=2e-12)
    assert_allclose(g.nominal.m_as(u.uGal), [1, -6], rtol=0, atol=2e-12)
    assert_allclose(v.nominal.m_as(unit) / K, [np.sqrt(3), 0], rtol=0, atol=2e-12)

    # With 1 m² per axis the cross-covariances give signed derivatives
    # per metre. Convert to X and T/R for the same roundoff allowance.
    beta_shift = beta.covariance(survey).m_as(u.uGal * u.m)
    g_shift = g.covariance(target).m_as(u.uGal * u.m)
    v_shift = v.covariance(target).m_as(unit * u.m)
    assert_allclose(R * beta_shift, db, rtol=0, atol=2e-12)
    assert_allclose(R * g_shift, dg, rtol=0, atol=2e-12)
    assert_allclose(R * v_shift / K, dv, rtol=0, atol=2e-12)


@pytest.mark.parametrize("radial", [0.0, 2.0**-48])
def test_unresolved_azimuthal_motion_in_a_zonal_field(radial):
    # At (3/5, 4/5, 0) the direction (-4/5, 3/5, 0) is due east.
    # A tiny radial component must remain unresolved, however small.
    shift = Quantity(0 * u.m, name="motion")
    xyz = Quantity.exact([0.6 * R, 0.8 * R, 0] * u.m)
    xyz += shift * np.array([-0.8 + radial, 0.6, 0])
    site = Site("A", Position(xyz, SURFACE, "F", T))
    sites = FieldSites({"A": site, "B": point(30), "C": point(60)})

    result = fit(observations(sites=sites))
    prediction = result.predict(sites)
    for values in (
        result.coefficients,
        prediction.inward.values,
        prediction.potential.values,
    ):
        assert bool(values.uncertainty.missing) == bool(radial)


def test_varying_radius_at_a_zonal_node_cannot_resolve_degree_two():
    # At sin(latitude) = 1/sqrt(3) only roundoff survives in the second
    # column. Normalising by its tiny signed responses would suggest rank two.
    latitude = np.degrees(np.arcsin(1 / np.sqrt(3)))
    sites = FieldSites({"A": point(latitude), "B": point(latitude, 2 * R)})
    data = observations(Quantity([4, 1] * u.uGal, uncertainty=1), sites)

    with pytest.raises(ValueError, match="rank"):
        fit(data)


def test_zero_field_retains_the_shared_reading_error():
    zero = Quantity(0 * u.uGal, uncertainty=1)
    readings = Quantity(np.zeros(3) * u.uGal, uncertainty=1) + zero
    result = fit(observations(readings))
    prediction = result.predict(FieldSites({"N": point(90, 2 * R)}))
    g, v = prediction.inward.values, prediction.potential.values

    # A common surface offset enters only the monopole. At 2R its responses
    # are 1/4 and 1/2, up to roundoff in the fit and unit conversion.
    assert g.nominal.magnitude[0] == v.nominal.magnitude[0] == 0
    assert_allclose(g.covariance(zero).m_as(u.uGal**2), [0.25], rtol=2e-14)
    actual = v.covariance(zero).m_as(u.m**2 / u.s**2 * u.uGal)
    assert_allclose(actual, [K / 2], rtol=2e-14)


def test_reduced_rows_preserve_information_and_ties_lose_the_datum():
    data = observations()
    rows = {
        "ab": GravityRow("difference", ("A", "B"), (-1, 1), ("A", "B")),
        "bc": GravityRow("difference", ("B", "C"), (-1, 1), ("B", "C")),
        "mean": GravityRow("mean", tuple("ABC"), (1 / 3,) * 3, tuple("ABC")),
    }
    d = csr_matrix([[-1, 1, 0], [0, -1, 1], [1 / 3] * 3])
    q = propagate([6, 12, 4] * u.uGal, (data.observations.values, d))
    values = ObservationVector(tuple(rows), q)
    reduced = replace(data, rows=rows, observations=values)
    beta = fit(reduced).coefficients
    control = fit(data).coefficients
    diff = beta - control
    assert_allclose(diff.nominal.magnitude, 0, atol=2e-12)
    assert_allclose(diff.uncertainty.std.magnitude, 0, atol=2e-12)

    del rows["mean"]
    ties = replace(data, rows=rows, observations=values.take(tuple(rows)))
    with pytest.raises(ValueError, match="rank"):
        fit(ties)


def test_gravity_and_background_share_a_source():
    noise = Quantity([-4, 2, 14] * u.uGal, uncertainty=1)
    background = Quantity(980000 * u.mGal, uncertainty=0.002)
    data = observations(noise + background)
    beta = fit(data, background).coefficients
    assert_allclose(beta.nominal.magnitude, [4, 16], rtol=0, atol=1e-6)
    assert_allclose(
        beta.covariance(beta).m_as(u.uGal**2),
        np.diag([1 / 3, 32 / 21]),
        rtol=0,
        atol=2e-12,
    )
    with pytest.raises(ValueError, match="order"):
        fit(data, ObservationVector(tuple("CBA"), noise))


def test_both_design_gains_propagate_the_equatorial_radius(monkeypatch):
    height = Quantity(0 * u.m, uncertainty=1)
    sites = FieldSites(
        {"A": point(0, height + R * u.m), "B": point(30), "C": point(60)}
    )

    def select_first_site(self, column):
        # Send each column's first entry to its own coefficient so that
        # either a swapped column or a missing response changes the result.
        gain = np.zeros_like(self.gain)
        gain[column, 0] = 1
        return gain

    monkeypatch.setattr(analysis.LinearSensitivity, "design_gain", select_first_site)
    result = fit(observations(sites=sites))

    # At the equator the columns are (R/r)² and −(R/r)⁴/2. At r = R,
    # the derivatives are −2/R and +2/R. The height variance is 1 m².
    actual = result.coefficients.covariance(height).m_as(u.uGal * u.m)
    assert_allclose(actual, [-2 / R, 2 / R], rtol=2e-14, atol=0)


def test_position_sensitivity_with_nonzero_residuals_and_a_shared_target():
    # One scalar affects the first site, its gravity and the prediction point.
    h = Quantity(0 * u.m, uncertainty=1)
    sites = FieldSites({"A": point(0, h + R * u.m), "B": point(30), "C": point(60)})
    noise = Quantity([-4, 4, 14] * u.uGal, uncertainty=[1, 2, 3])
    slope = 2e-6
    gravity = noise + h * ([slope, 0.0, 0.0] * u.uGal / u.m)
    result = fit(observations(gravity, sites))
    target = FieldSites({"held": point(45, h + R * u.m)})
    pred = result.predict(target)

    def direct(dh):
        # Direct weighted normal equations for a small, well-scaled control.
        # Hold the covariance fixed as the coordinates change.
        q = R / (R + dh)
        x = np.array([[q * q, -0.5 * q**4], [1.0, -0.125], [1.0, 0.625]])
        w = np.diag([1 / (1 + slope * slope), 0.25, 1 / 9])
        y = np.array([-4 + slope * dh, 4, 14])
        c, a = np.linalg.solve(x.T @ w @ x, x.T @ w @ y)
        return np.array(
            [c, a, c * q * q + 0.25 * a * q**4, K * (c * q + a * q**3 / 12)]
        )

    # A 10 m step keeps the O((dh/R)^2) truncation below the tolerance.
    expected = (direct(10.0) - direct(-10.0)) / 20.0
    assert result.chi_square > 0
    actual = []
    for value in (result.coefficients, pred.inward.values, pred.potential.values):
        actual.extend(value.covariance(h).magnitude)
    assert_allclose(actual, expected, rtol=2e-8, atol=5e-15)


def test_unrepresentable_design_sensitivity():
    # A synthetic uncertainty below sqrt(tiny) gives a subnormal formal
    # variance. Refuse the derivative even though the fitted values are zero.
    data = observations(Quantity([0, 0, 0] * u.uGal, uncertainty=1e-154))
    with pytest.raises(FloatingPointError, match="variance underflow"):
        fit(data)


def test_uncertainty_and_geometry_guards():
    with pytest.raises(ValueError, match="Unresolved"):
        fit(observations(Quantity([1, 2, 3] * u.uGal)))
    with pytest.raises(ValueError, match="Singular"):
        fit(observations(Quantity(0 * u.uGal, uncertainty=1) + [1, 2, 3] * u.uGal))
    with pytest.raises(ValueError, match="positive definite"):
        fit(observations(Quantity.exact([1, 2, 3] * u.uGal)))
    with pytest.raises(ValueError, match="rank"):
        fit(observations(sites=FieldSites({k: point(30) for k in "ABC"})))
    data = observations()
    with pytest.raises(ValueError, match="labelled"):
        fit(data, background=np.zeros(3) * u.uGal)
    with pytest.raises(ValueError, match="body"):
        fit_two_mode_gravity(data, body="Moon", radius=R * u.m, background=0 * u.uGal)
    with pytest.raises(ValueError, match="radius"):
        fit_two_mode_gravity(data, body="Earth", radius=0 * u.m, background=0 * u.uGal)
    with pytest.raises(ValueError, match="frame"):
        fit(data).predict(FieldSites({"other": point(45, frame="G")}))


def test_huber_sensitivity_requires_unambiguous_groups_and_sources():
    shared = Quantity(0 * u.uGal, uncertainty=2)
    data = observations(Quantity([-4, 2, 14] * u.uGal, uncertainty=1) + shared)
    groups = {"A": 0, "B": 1, "C": 2}
    model = dict(body="Earth", radius=R * u.m, background=0 * u.uGal)

    # True compares equal to group 1 and would silently join two rows.
    with pytest.raises(ValueError, match="group name"):
        fit_two_mode_gravity(data, **model, huber_groups={**groups, "C": True})
    with pytest.raises(TypeError, match="ordered sequence"):
        fit_two_mode_gravity(
            data, **model, huber_groups=groups, shared_sources=set(shared.responses)
        )


def test_correlated_ties_cannot_resolve_an_ulp_in_radius():
    # One binary64 step at Earth radius must not introduce a monopole
    # column when the ties share a much larger common error.
    sites = FieldSites(
        {
            "A": point(0),
            "B": point(45, np.nextafter(float(R), np.inf) * u.m),
            "C": point(90),
        }
    )
    rows = {
        "ab": GravityRow("difference", ("A", "B"), (-1, 1), ("A", "B")),
        "bc": GravityRow("difference", ("B", "C"), (-1, 1), ("B", "C")),
    }
    q = Quantity([4, 4.01] * u.uGal, uncertainty=0.01) + Quantity(
        0 * u.uGal, uncertainty=1
    )
    values = ObservationVector(tuple(rows), q)
    data = GravityObservations(
        sites, values, rows, "zero-tide", "residual", observable="inward-radial-gravity"
    )
    with pytest.raises(ValueError, match="rank"):
        fit(data)

    # A resolved radial baseline really does separate the two modes.
    sites = FieldSites({"A": point(0), "B": point(45, 2 * R), "C": point(90)})
    middle = 4 / 4 + 16 / 64
    ties = Quantity([middle + 4, 20 - middle] * u.uGal, uncertainty=1)
    data = replace(data, sites=sites, observations=ObservationVector(tuple(rows), ties))
    assert_allclose(
        fit(data).coefficients.nominal.m_as(u.uGal), [4, 16], rtol=0, atol=2e-12
    )


def test_rotating_gravity_magnitude_cannot_drive_a_radial_fit():
    sites = FieldSites({"equator": point(0), "inclined": point(45)})
    # At 45° the outward and equatorward centrifugal components are
    # both ω²R/2. Only the outward component changes the radial background.
    spin = (7.292115e-5) ** 2 * R
    inward = 3.986004418e14 / R**2 - spin * np.array([1, 0.5])
    magnitude = np.hypot(inward, [0, spin / 2])
    assert (magnitude[1] - inward[1]) * 1e8 > 1400  # µGal

    background = ObservationVector(sites.ids, Quantity.exact(inward * 1e8 * u.uGal))
    data = observations(Quantity(magnitude * 1e8 * u.uGal, uncertainty=1), sites)
    with pytest.raises(ValueError, match="radial"):
        fit(replace(data, observable="gravity-magnitude"), background)
    with pytest.raises(ValueError, match="radial"):
        fit(replace(data, observable=None), background)

    radial = observations(Quantity(inward * 1e8 * u.uGal, uncertainty=1), sites)
    result = fit(radial, background)
    assert_allclose(result.coefficients.nominal.m_as(u.uGal), 0, rtol=0, atol=0)
