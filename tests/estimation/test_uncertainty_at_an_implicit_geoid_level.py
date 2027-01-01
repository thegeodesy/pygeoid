import numpy as np
import pytest
from scipy.optimize import brentq
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.fields import FieldSites
from thegeodesy.geometry import Ellipsoid, Position, Site
from thegeodesy.gravity import centrifugal
from thegeodesy.metrology import Quantity, Source
from thegeodesy.referencing import Epoch

from pygeoid.estimation._geoid_modes import _geoid_modes

POT = u.m**2 / u.s**2
ACC = u.m / u.s**2
GM = u.m**3 / u.s**2
RATE = u.rad / u.s
IDS = ("equator", "inclined")
TOLS = dict(potential_tol=1e-10 * POT, minimum_gradient=0.1 * ACC)


def measured(value, responses):
    return Quantity.from_responses(value, {k: [[a]] for k, a in responses.items()})


def ob(values, ids=IDS, mask=(False, False)):
    return ObservationVector(ids, values, mask)


def nominal(values, unit, ids=IDS, mask=(False, False)):
    return ob(Quantity.exact(np.array(values) * unit), ids, mask)


def _radii(gm, omega, offset, w0, cos2):
    # Direct independent level solves on the decreasing inner branch.
    return np.array(
        [
            brentq(
                lambda r: gm / r + omega**2 * r * r * c2 / 2 + offset - w0,
                8,
                12,
                xtol=1e-12,
                rtol=4 * np.finfo(float).eps,
            )
            for c2 in cos2
        ]
    )


def test_rotating_monopole_against_perturbed_direct_roots():
    gm, omega, w0 = 300.0, 0.1, 30.5
    reference_radius = 9.0
    phi = np.deg2rad([0, 60])
    cos2 = np.cos(phi) ** 2
    radii = _radii(gm, omega, 0, w0, cos2)
    height = radii - reference_radius
    surface = Ellipsoid("S", "Earth", reference_radius * u.m, 0)
    epoch = Epoch(2451545, scale="tt")
    sites = FieldSites(
        {
            key: Site(
                key,
                Position.from_spherical(
                    lat * u.rad,
                    0 * u.deg,
                    r * u.m,
                    ellipsoid=surface,
                    frame="F",
                    epoch=epoch,
                ),
            )
            for key, lat, r in zip(IDS, phi, radii, strict=True)
        }
    )

    spin = Source("rotation", True)
    shared = Source("model and datum", True)
    common = Source("common unknown potential zero", False)
    observation = Source("datum observation", True)
    slope = Source("derivative only", False)
    speed = measured(omega * RATE, {spin: 0.02})
    mass = measured(gm * GM, {shared: 2})
    offset = measured(0 * POT, {common: 0.4})
    datum = measured(w0 * POT, {common: 0.4, shared: 0.3, observation: -0.1})

    # Evaluate total potential at fixed nominal radii with the published
    # centrifugal field and the signed angular-speed measurement.
    wp = (
        mass / sites.radii
        + centrifugal(sites, speed, body="Earth").samples.rows.values
        + offset
    )
    # Derivative has explicit angular speed and GM responses too. The
    # derivative-only mode is unknown and must not create a first-order
    # height error at the root.
    derivative = (
        -mass / (sites.radii * sites.radii)
        + ((speed / (1 * u.rad)) * (speed / (1 * u.rad)) * sites.radii * cos2)
        + measured(0 * ACC, {slope: 0.07})
    )
    result = _geoid_modes(
        nominal(height, u.m),
        ob(wp).take(IDS[::-1]),
        datum,
        ob(derivative).take(IDS[::-1]),
        **TOLS,
    )
    assert result.height.ids == IDS
    np.testing.assert_array_equal(result.height.values.nominal.m_as(u.m), height)
    np.testing.assert_allclose(
        result.residual.values.nominal.m_as(POT), 0, atol=1e-10, rtol=0
    )
    D = -gm / radii**2 + omega**2 * radii * cos2
    np.testing.assert_allclose(
        result.radial_derivative.values.nominal.m_as(ACC), D, atol=2e-15, rtol=0
    )
    np.testing.assert_allclose(
        result.inverse_derivative.values.nominal.m_as(u.s**2 / u.m),
        1 / D,
        atol=2e-15,
        rtol=0,
    )

    # Explicit labelled directions (dGM,domega,dW offset,dW0).
    cases = [
        (spin, 0, 0.02, 0, 0),
        (shared, 2, 0, 0, 0.3),
        (common, 0, 0, 0.4, 0.4),
        (observation, 0, 0, 0, -0.1),
    ]
    analytic_columns = []
    for source, dgm, domega, do, dw0 in cases:
        fixed = dgm / radii + omega * radii**2 * cos2 * domega + do
        expected = (dw0 - fixed) / D
        actual = result.height.values.responses[source].toarray()[:, 0]
        np.testing.assert_allclose(actual, expected, atol=3e-16, rtol=0)
        for step in (1e-3, 2e-4):
            plus = _radii(
                gm + step * dgm, omega + step * domega, step * do, w0 + step * dw0, cos2
            )
            minus = _radii(
                gm - step * dgm,
                omega - step * domega,
                -step * do,
                w0 - step * dw0,
                cos2,
            )
            # Central differences at two steps: error from <1e-12 m
            # root tolerance and smooth local rational/quadratic field.
            np.testing.assert_allclose(
                (plus - minus) / (2 * step), expected, atol=1e-8, rtol=0
            )
        if source.known:
            analytic_columns.append(expected)
    assert result.height.values.responses[common].nnz == 0
    assert slope in result.radial_derivative.values.responses
    assert slope not in result.height.values.responses
    matrix = np.column_stack(analytic_columns)
    np.testing.assert_allclose(
        result.height.values.covariance(result.height.values).m_as(u.m**2),
        matrix @ matrix.T,
        atol=3e-17,
        rtol=0,
    )


def test_masks_identity_and_unknown_observation():
    source = Source("observation", False)
    w = Quantity.from_responses([30, 999] * POT, {source: [[1], [1]]})
    d = nominal([-2, 0], ACC)
    r = _geoid_modes(
        nominal([1, 2], u.m),
        ob(w, mask=(False, True)),
        Quantity.exact(30 * POT),
        d,
        **TOLS,
    )
    assert r.height.mask == (False, True)
    assert r.potential.mask == (False, True)
    np.testing.assert_array_equal(
        r.inverse_derivative.values.nominal.m_as(u.s**2 / u.m), [-0.5, 0]
    )
    np.testing.assert_array_equal(
        r.height.values.responses[source].toarray(), [[0.5], [0]]
    )
    with pytest.raises(ValueError, match="Unknown covariance"):
        r.height.values.covariance(r.height.values)
    with pytest.raises(ValueError, match="identities"):
        _geoid_modes(
            nominal([1, 2], u.m),
            ob(w, ids=("equator", "wrong")),
            Quantity.exact(30 * POT),
            d,
            **TOLS,
        )


def test_singular_root_residual_and_threshold():
    h = nominal([1, 2], u.m)
    w = nominal([30, 30], POT)
    datum = Quantity.exact(30 * POT)
    near = nominal([-1e-8, -1e-8], ACC)
    with pytest.raises(ValueError, match="poorly conditioned"):
        _geoid_modes(h, w, datum, near, **TOLS)
    r = _geoid_modes(h, w, datum, near, **(TOLS | dict(minimum_gradient=1e-8 * ACC)))
    np.testing.assert_array_equal(
        r.inverse_derivative.values.nominal.m_as(u.s**2 / u.m), [-1e8, -1e8]
    )
    for vals in ([0, -2], [1, -2]):
        with pytest.raises(ValueError, match="Singular"):
            _geoid_modes(h, w, datum, nominal(vals, ACC), **TOLS)
    with pytest.raises(ValueError, match="residual"):
        _geoid_modes(h, nominal([30, 31], POT), datum, nominal([-2, -2], ACC), **TOLS)
    with pytest.raises(ValueError, match="positive"):
        _geoid_modes(
            h,
            w,
            datum,
            nominal([-2, -2], ACC),
            **(TOLS | dict(minimum_gradient=0 * ACC)),
        )
    with pytest.raises(ValueError, match="nominal"):
        _geoid_modes(
            ob(Quantity([1, 2] * u.m, uncertainty=1)),
            w,
            datum,
            nominal([-2, -2], ACC),
            **TOLS,
        )


def test_labelled_datum_and_explicit_unit_conversion():
    h = nominal([100, 200], u.cm)
    w = nominal([3000, 4000], u.m**2 / u.s**2)
    source = Source("shared datum", True)
    datum = ob(
        Quantity.from_responses([4000, 3000] * POT, {source: [[2], [1]]}), IDS[::-1]
    )
    d = nominal([-200, -400], u.cm / u.s**2)
    r = _geoid_modes(h, w, datum, d, **TOLS)
    np.testing.assert_array_equal(r.height.values.nominal.m_as(u.m), [1, 2])
    np.testing.assert_array_equal(
        r.height.values.responses[source].toarray(), [[-0.5], [-0.5]]
    )
