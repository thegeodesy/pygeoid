from uuid import UUID

import numpy as np
import pytest
from thegeodesy import earth, u
from thegeodesy.metrology import Quantity, Source
from thegeodesy.numerics import Harmonics

from pygeoid.models._water_support import _water_support


def _select(rows, **changes):
    opts = dict(
        degree=2,
        reference_identity="invented monthly reference",
        frame="CE",
        body="Earth",
        normalisation="4pi",
        degree_zero="include",
        degree_zero_reason="declared mass anomaly retained",
        degree_one="replace",
    )
    return _water_support(rows, **(opts | changes))


def _month(month, *, degree_two=False):
    # Precomputed equivalent-water coefficients in metres, not a substitute
    # for a missing inverse-load capability on the minimum release.
    solution = Harmonics([0, 6, 0, 0, 0, 0], [0, 0, -4, 0, 0, 0])
    return (
        month,
        "invented monthly reference",
        solution,
        [True, True, degree_two],
        (f"matched replacement {month}", [6, 0] * u.m, [0, -4] * u.m),
    )


def test_observed_zeros_missing_degree_and_gap_across_series():
    dec = _month((2024, 12))
    feb = _month((2025, 2), degree_two=True)
    rows = [dec, ((2025, 1), None, None, None, None), feb]
    result = _select(rows)
    assert [r.month for r in result.rows] == [(2024, 12), (2025, 1), (2025, 2)]
    assert result.reference_identity == "invented monthly reference"
    assert result.common_observed_degrees == (True, True, False)
    assert result.excluded_degrees == ()
    assert result.degree_zero_reason == "declared mass anomaly retained"
    a, gap, b = result.rows
    assert a.solution is dec[2] and b.solution is feb[2]
    assert a.observed_degrees == (True, True, False) and a.missing_degrees == (2,)
    assert b.observed_degrees == (True, True, True) and b.missing_degrees == ()
    assert (
        gap.solution is None
        and gap.observed_degrees is None
        and gap.nominal_metres() is None
    )
    assert a.replacement == ("matched replacement (2024, 12)", (6.0, 0.0), (0.0, -4.0))
    c, s = a.nominal_metres()
    assert c.units == s.units == u.m
    np.testing.assert_array_equal(c.magnitude[:3], [0, 6, 0])
    np.testing.assert_array_equal(s.magnitude[:3], [0, 0, -4])
    assert np.isnan(c.magnitude[3:]).all() and np.isnan(s.magnitude[3:]).all()
    np.testing.assert_array_equal(b.nominal_metres()[0].magnitude[3:], 0)
    # Rendered unavailable degree does not fill the original coefficient data.
    np.testing.assert_array_equal(dec[2].cosine[3:], 0)
    dec[3][2] = True
    assert a.observed_degrees == (True, True, False)
    assert _select([rows[1]]).common_observed_degrees is None


def test_explicit_low_degrees_and_invalid_support():
    a = _month("A")
    excluded = (
        "B",
        a[1],
        Harmonics([0, 0, 0, 0, 0, 0], [0] * 6),
        [False, False, True],
        None,
    )
    r = _select(
        [excluded],
        degree_zero="exclude",
        degree_zero_reason="remove mass",
        degree_one="exclude",
    )
    assert r.excluded_degrees == (0, 1)
    assert r.rows[0].missing_degrees == ()
    c, _ = r.rows[0].nominal_metres()
    assert np.isnan(c.magnitude[:3]).all()
    np.testing.assert_array_equal(c.magnitude[3:], 0)
    for row, opts in (
        (a[:-1] + (None,), {}),
        (a[:-1] + (("wrong values", [6, 1] * u.m, [0, -4] * u.m),), {}),
        (a[:3] + ([True, False, False], a[-1]), {}),
        (a[:3] + ([False, True, False], a[-1]), {}),
        (a[:3] + ([1, 1, 0], a[-1]), {}),
        (a[:2] + (Harmonics([0, 6, 0, 1, 0, 0], [0, 0, -4, 0, 0, 0]),) + a[3:], {}),
        (a, {"degree_one": "exclude"}),
        (a, {"degree_zero_reason": ""}),
        (a, {"degree_one": "include"}),
    ):
        with pytest.raises(ValueError):
            _select([row], **opts)
    with pytest.raises(ValueError, match="Duplicate"):
        _select([a, a])
    with pytest.raises(ValueError, match="reference"):
        _select([a[:1] + ("another reference",) + a[2:]])
    with pytest.raises(ValueError, match="Gap"):
        _select([("gap", a[1], None, None, None)])


def test_released_inverse_response_solution_retains_source_identity():
    if not hasattr(earth, "surface_load_coefficient_responses"):
        # This branch requires the published .22 inverse response interface.
        # Do not reconstruct an inverse using lower-release internals.
        assert not hasattr(earth, "LoadCoefficientResponses")
        return
    source = Source("shared", True, UUID(int=1))
    cosine = Quantity.from_responses(
        [0, 1, 0, 0, 0, 0] * u.dimensionless,
        {source: np.array([[0.0], [2.0], [0.0], [0.0], [0.0], [0.0]])},
    )
    solution = earth.surface_load_coefficient_responses(
        cosine,
        [0, 0, -2 / 3, 0, 0, 0] * u.dimensionless,
        radius=2 * u.m,
        mean_density=3 * u.kg / u.m**3,
        density=1 * u.kg / u.m**3,
        k_prime=[0, 0, -1],
        frame="CE",
        normalisation="4pi",
        degree_zero="include",
        degree_one="include",
        observed_degrees=[True, True, False],
        inverse=True,
    )
    # Independent inverse factor for n=1: 2*(3)*(3)/(3*1*(1+0)) = 6 m.
    # Missing n=2 has a singular response k=-1; no inversion is attempted.
    row = (
        "A",
        "invented monthly reference",
        solution,
        [True, True, False],
        ("matched", [6, 0] * u.m, [0, -4] * u.m),
    )
    result = _select([row])
    assert result.rows[0].solution is solution
    c, s = result.rows[0].nominal_metres()
    np.testing.assert_allclose(c.magnitude[:3], [0, 6, 0], rtol=0, atol=2e-15)
    np.testing.assert_allclose(s.magnitude[:3], [0, 0, -4], rtol=0, atol=2e-15)
    assert np.isnan(c.magnitude[3:]).all()
    np.testing.assert_allclose(
        solution.cosine.responses[source].toarray().ravel(),
        [0, 12, 0, 0, 0, 0],
        rtol=0,
        atol=2e-15,
    )
    with pytest.raises(ValueError, match="disagrees"):
        _select([row[:3] + ([True, True, True], row[-1])])
    invalid = solution._replace(
        cosine=Quantity.from_responses(
            solution.cosine.nominal,
            {source: np.array([[0.0], [12.0], [0.0], [1.0], [0.0], [0.0]])},
        )
    )
    with pytest.raises(ValueError, match="responses"):
        _select([row[:2] + (invalid,) + row[3:]])


def test_existing_water_height_solution_and_excluded_degrees():
    from pygeoid.models import GravityModel
    from pygeoid.models._water_height import _water_height

    model = GravityModel(
        name="Synthetic",
        body="Earth",
        frame="CE",
        tide_system="zero-tide",
        gm=8 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics([0, 0, 0, 0, 0, 1], [0] * 6),
    )
    options = dict(
        reference_identity="invented monthly reference",
        complete=True,
        frame="CE",
        normalisation="4pi",
        radius=model.radius,
        mean_density=3 * u.kg / u.m**3,
        density=1 * u.kg / u.m**3,
        k_prime=[-1, -1, -0.5],
        degree_zero="exclude",
        degree_one="exclude",
    )
    if not hasattr(earth, "inverse_surface_load_coefficients"):
        with pytest.raises(NotImplementedError, match="0.0.22"):
            _water_height(model, **options)
        return
    identity, solution = _water_height(model, **options)
    result = _select(
        [("A", identity, solution, [False, False, True], None)],
        degree_zero="exclude",
        degree_zero_reason="explicit mass exclusion",
        degree_one="exclude",
    )
    c, s = result.rows[0].nominal_metres()
    assert np.isnan(c.magnitude[:3]).all()
    # Independent n=2 inverse transfer is 20 m; observed zeros retained.
    np.testing.assert_allclose(c.magnitude[3:], [0, 0, 20], rtol=0, atol=8e-15)
    np.testing.assert_array_equal(s.magnitude[3:], [0, 0, 0])
