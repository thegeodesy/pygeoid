import numpy as np
import pytest
from thegeodesy import earth, u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.metrology import Quantity, Source

from pygeoid.estimation._water_responses import _water_responses


def test_fixed_mass_water_density_response():
    source = Source("water density", True)
    density_unit = u.kg / u.m**3
    nominal = 2 * density_unit
    density = Quantity.from_responses(nominal, {source: [[0.25]]})
    # Degree-two C22 = 0.4; negative and positive longitudes of the
    # P22*cos(2*lambda) pattern have opposite signed water anomaly.
    c = np.array([0, 0, 0, 0, 0, 0.4])
    s = np.zeros(6)
    kw = dict(
        sphere=Ellipsoid("sphere", "Earth", 2 * u.m, 0),
        mean_density=3 * density_unit,
        frame="CE",
        normalisation="4pi",
        degree_zero="exclude",
        degree_one="exclude",
        observed_degrees=[True, True, True],
        ids=("positive", "negative", "pole", "masked"),
        mask=[False, False, False, True],
        block_size=1,
    )

    def solve(rho, coeff=c):
        return _water_responses(
            coeff * u.dimensionless,
            s * u.dimensionless,
            [0, 0, -0.5],
            [0, 0, 90, 0] * u.deg,
            [0, 90, 0, 45] * u.deg,
            density=rho,
            **kw,
        )

    if not hasattr(earth, "surface_load_coefficient_responses"):
        with pytest.raises(NotImplementedError, match="0.0.22"):
            solve(density)
        return
    actual = solve(density)
    assert actual.active_ids == kw["ids"][:3]
    assert actual.mask.tolist() == kw["mask"]
    assert actual.coefficients.observed_degrees.tolist() == [False, False, True]
    # At fixed coefficient (fixed surface mass), inverse factor is
    # a*mean_density*5/(3*rho*(1+k))=10 m. Heights +/- 4*sqrt(15)/2 m.
    # Density response dH = -H*d(rho)/rho = -H/8.
    expected = np.array([2 * np.sqrt(15), -2 * np.sqrt(15), 0])
    np.testing.assert_allclose(
        actual.heights.nominal.m_as(u.m), expected, rtol=0, atol=2e-14
    )
    np.testing.assert_allclose(
        actual.coefficients.cosine.responses[source].toarray().ravel(),
        [0, 0, 0, 0, 0, -0.5],
        atol=2e-15,
        rtol=0,
    )
    response = actual.heights.responses[source].toarray().ravel()
    np.testing.assert_allclose(response, -expected / 8, atol=2e-14, rtol=0)

    # Perturb the exact density alone in the declared shared direction.
    eps = 1e-4
    plus = solve(nominal + eps * 0.25 * density_unit).heights.nominal.m_as(u.m)
    minus = solve(nominal - eps * 0.25 * density_unit).heights.nominal.m_as(u.m)
    np.testing.assert_allclose(
        (plus - minus) / (2 * eps), response, rtol=3e-9, atol=2e-10
    )
    np.testing.assert_allclose(
        solve(4 * density_unit).heights.nominal.m_as(u.m),
        expected / 2,
        atol=2e-14,
        rtol=0,
    )
    # Shared source cancels for identical heights; opposite signs at
    # the same density are anti-correlated, not independent.
    common = actual.heights - solve(density).heights
    np.testing.assert_array_equal(
        common.covariance(common).m_as(u.m**2), np.zeros((3, 3))
    )
    expected_covariance = np.outer(-expected / 8, -expected / 8)
    np.testing.assert_allclose(
        actual.heights.covariance(actual.heights).m_as(u.m**2),
        expected_covariance,
        atol=2e-14,
        rtol=0,
    )
    assert actual.heights.covariance(actual.heights).m_as(u.m**2)[0, 1] < 0

    # Zero mass is a represented zero, not missing: its density response vanishes.
    zero = solve(density, np.zeros(6))
    np.testing.assert_array_equal(zero.heights.nominal.m_as(u.m), np.zeros(3))
    np.testing.assert_array_equal(
        zero.heights.covariance(zero.heights).m_as(u.m**2), np.zeros((3, 3))
    )
    for invalid in (0 * density_unit, -1 * density_unit):
        with pytest.raises(ValueError):
            solve(invalid)
