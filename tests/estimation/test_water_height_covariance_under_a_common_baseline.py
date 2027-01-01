from dataclasses import replace

import numpy as np
import pytest
from thegeodesy import earth, u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.metrology import Quantity, Source
from thegeodesy.numerics import Harmonics

from pygeoid.estimation._monthly_responses import _monthly_responses
from pygeoid.estimation._water_reference import _water_reference
from pygeoid.models import GravityModel

HAS_INVERSE = hasattr(earth, "surface_load_coefficient_responses")
COMMON = Source("common gravity", True)
JOINT = Source("shared gravity and Love", True)
LOVE = Source("Love only", True)
GRAVITY = Source("changing gravity", True)
LOW = Source("excluded degree", True)
UNKNOWN = Source("unknown gravity", False)
SOURCES = COMMON, JOINT, LOVE, GRAVITY, LOW
MONTHS = ((2024, 1), (2024, 3), (2024, 4))
GAP = (2024, 2)
IDS = ("equator-c", "equator-s", "pole")
C = np.array([2.0, 4.0, 8.0])
S = np.array([1.0, -1.0, 2.0])
DC = np.array([0.25, -0.5, 0.125])
DS = np.array([0.0, 0.125, -0.25])
MASKS = ([False, False, True], [False, True, False], [False, False, True])
K = Quantity.from_responses(
    [-1, -1, -0.5] * u.dimensionless,
    {
        JOINT: np.array([0, 0, 0.0625])[:, None],
        LOVE: np.array([0.125, 0, 0.03125])[:, None],
    },
)


def _row(i, weight, *, unknown=False):
    # Include nonzero raw degree-zero and degree-one coefficients which
    # are observed but deliberately excluded from the inverse.
    c = np.array([10 + 10 * i, 2 + i, 0, 0, 0, C[i]])
    s = np.array([0.0, 0.0, 0.0, 0.0, 0.0, S[i]])
    m = GravityModel(
        name=str(MONTHS[i]),
        body="Earth",
        frame="CE",
        tide_system="zero-tide",
        gm=8 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics(c, s),
    )
    a = {
        COMMON: np.array([0, 0, 0, 0, 0, 0.75])[:, None],
        JOINT: np.array([0, 0, 0, 0, 0, C[i] / 8])[:, None],
        GRAVITY: np.array([0, 0, 0, 0, 0, DC[i]])[:, None],
        LOW: np.array([i + 1.0, 2 * i, 0, 0, 0, 0])[:, None],
    }
    if unknown and i == 0:
        a[UNKNOWN] = np.array([0, 0, 0, 0, 0, 1.0])[:, None]
    b = {
        COMMON: np.array([0, 0, 0, 0, 0, 0.5])[:, None],
        JOINT: np.array([0, 0, 0, 0, 0, S[i] / 8])[:, None],
        GRAVITY: np.array([0, 0, 0, 0, 0, DS[i]])[:, None],
    }
    return (
        MONTHS[i],
        m,
        weight,
        Quantity.from_responses(c * u.dimensionless, a),
        Quantity.from_responses(s * u.dimensionless, b),
        MASKS[i],
    )


def _rows(weights, *, unknown=False):
    a, b, c = [_row(i, w, unknown=unknown) for i, w in enumerate(weights)]
    return [a, (GAP, None, 0, None, None, None), b, c]


def solve(rows, **kw):
    settings = (
        dict(
            reference_identity="Jan-Mar",
            complete=True,
            gap_policy="skip",
            k_prime=K,
            sphere=Ellipsoid("sphere", "Earth", 2 * u.m, 0),
            mean_density=3 * u.kg / u.m**3,
            density=1 * u.kg / u.m**3,
            frame="CE",
            normalisation="4pi",
            degree_zero="exclude",
            degree_one="exclude",
            observed_degrees=[True, True, True],
            ids=IDS,
            block_size=1,
        )
        | kw
    )
    return _water_reference(rows, [0, 0, 90] * u.deg, [0, 45, 0] * u.deg, **settings)


def _response(q, source):
    matrix = q.responses.get(source)
    return np.zeros(q.nominal.size) if matrix is None else matrix.toarray().ravel()


def _analytic(weights):
    # For n=2: a mean_density*(2n+1)/(3 rho (1+k))=20 m.
    # The only retained degree-order is 2,2. On the equator
    # P22=sqrt(15)/2, and at the pole it is zero.
    weights = np.asarray(weights) / sum(weights)
    v = np.stack((C, S), axis=1)
    anomaly = v - weights @ v
    modes = np.zeros((3, 2, len(SOURCES)))
    modes[:, :, 0] = [0.75, 0.5]
    modes[:, :, 1] = v / 8
    modes[:, :, 3] = np.stack((DC, DS), axis=1)
    dv = modes - np.einsum("m,mij->ij", weights, modes)
    dk = np.array([0, 0.0625, 0.03125, 0, 0])
    derivative = 20 * (dv - anomaly[:, :, None] * dk / 0.5)
    basis = np.array([[np.sqrt(15) / 2, 0], [0, np.sqrt(15) / 2], [0, 0]])
    values, response, labels = [], [], []
    for month, x, d, mask in zip(MONTHS, anomaly, derivative, MASKS, strict=True):
        active = ~np.array(mask)
        values.extend((basis @ (20 * x))[active])
        response.extend((basis @ d)[active])
        labels.extend((month, i) for i, used in zip(IDS, active, strict=True) if used)
    return np.array(values), np.array(response), tuple(labels)


def test_explicit_released_minimum_capability():
    if not HAS_INVERSE:
        with pytest.raises(NotImplementedError, match="0.0.22"):
            solve(_rows([1, 1, 0]))
        return
    assert solve(_rows([1, 1, 0])).reference_identity == "Jan-Mar"


@pytest.mark.skipif(not HAS_INVERSE, reason="Released inverse responses require 0.0.22")
def test_common_baseline_and_changed_reference():
    first = solve(_rows([1, 1, 0]))
    alternate = solve(_rows([1, 0, 1]), reference_identity="Jan-Apr")
    for result, weights, identity in (
        (first, [1, 1, 0], "Jan-Mar"),
        (alternate, [1, 0, 1], "Jan-Apr"),
    ):
        assert result.reference_identity == identity
        assert [r.month for r in result.months] == [MONTHS[0], GAP, *MONTHS[1:]]
        assert result.months[1].anomaly is result.months[1].water is None
        assert result.reference[0] == MONTHS
        w = np.asarray(weights) / sum(weights)
        np.testing.assert_array_equal(result.reference[1], w)
        assert result.reference_measurements[0].nominal.magnitude[5] == w @ C
        assert _response(result.reference_measurements[0], COMMON)[5] == 0.75
        expected, responses, ids = _analytic(weights)
        assert result.active_ids == ids
        np.testing.assert_allclose(
            result.heights.nominal.m_as(u.m), expected, atol=2e-13, rtol=0
        )
        for i, source in enumerate(SOURCES):
            np.testing.assert_allclose(
                _response(result.heights, source), responses[:, i], atol=2e-13, rtol=0
            )
        np.testing.assert_array_equal(
            _response(result.heights, COMMON), np.zeros(len(ids))
        )
        assert np.max(abs(_response(result.heights, JOINT))) < 2e-13
        # Across-month covariance includes the shared baseline and Love
        # number, not just independent per-month variances.
        np.testing.assert_allclose(
            result.covariance().m_as(u.m**2),
            responses @ responses.T,
            atol=5e-12,
            rtol=2e-14,
        )
        assert abs(result.covariance().m_as(u.m**2)[0, 2]) > 0.01
        # Check the selected coefficient mode against the existing signed
        # monthly-response adapter as a second independently centred path.
        raw = {k: np.eye(6)[5, :, None] * a for k, a in zip(MONTHS, DC, strict=True)}
        raw[GAP] = None
        old = _monthly_responses(result.reference, raw, [5], [[1.0]], sources=("dC",))
        assert old["ids"] == tuple(r.month for r in result.months)
        selected = [
            np.nan if r.anomaly is None else _response(r.anomaly[0], GRAVITY)[5]
            for r in result.months
        ]
        np.testing.assert_allclose(
            selected, old["residual_response"][:, 0, 0], atol=1e-15, rtol=0
        )
        for row in result.months:
            if row.water is None:
                continue
            np.testing.assert_array_equal(
                row.water.coefficients.observed_degrees, [False, False, True]
            )
            np.testing.assert_array_equal(
                row.water.coefficients.cosine.nominal.m_as(u.m)[:3], [0, 0, 0]
            )
            np.testing.assert_array_equal(
                _response(row.water.coefficients.cosine, LOW), np.zeros(6)
            )
            # Raw excluded anomalies retained separately from inverse.
            original_c00 = np.array([10.0, 20.0, 30.0])
            assert row.anomaly[0].nominal.magnitude[0] == (
                original_c00[MONTHS.index(row.month)] - w @ original_c00
            )
            np.testing.assert_array_equal(
                _response(row.anomaly[0], COMMON), np.zeros(6)
            )
    assert not np.allclose(
        first.covariance().m_as(u.m**2), alternate.covariance().m_as(u.m**2)
    )


@pytest.mark.skipif(not HAS_INVERSE, reason="Released inverse responses require 0.0.22")
def test_unknown_source_and_all_masked_month():
    rows = _rows([1, 1, 0], unknown=True)
    rows[-1] = (*rows[-1][:-1], [True, True, True])
    result = solve(rows)
    assert result.months[-1].water is not None
    assert result.months[-1].water.heights is None
    assert result.months[-1].water.mask.all()
    assert all(m != MONTHS[-1] for m, _ in result.active_ids)
    assert UNKNOWN in result.heights.responses
    with pytest.raises(ValueError, match="unknown"):
        result.covariance()
    _, response, ids = _analytic([1, 1, 0])
    keep = [i for i, (m, _) in enumerate(ids) if m != MONTHS[-1]]
    r = response[keep]
    np.testing.assert_allclose(
        result.covariance(known_only=True).m_as(u.m**2), r @ r.T, atol=5e-12, rtol=2e-14
    )


@pytest.mark.skipif(not HAS_INVERSE, reason="Released inverse responses require 0.0.22")
def test_invalid_support_and_singular_included_degree():
    rows = _rows([1, 1, 0])
    for bad in (
        {"gap_policy": "reject"},
        {"observed_degrees": [True, False, True]},
        {"degree_zero": "include"},
        {"complete": False},
        {"frame": "other"},
        {"observed_degrees": [True, 1, True]},
    ):
        with pytest.raises(ValueError):
            solve(rows, **bad)
    with pytest.raises(ValueError, match="Duplicate"):
        solve([*rows, rows[0]])
    wrong = rows.copy()
    month, model, w, c, s, mask = wrong[0]
    wrong[0] = (month, model, w, c + 1 * u.dimensionless, s, mask)
    with pytest.raises(ValueError, match="does not match"):
        solve(wrong)
    wrong[0] = (month, replace(model, tide_system="mean-tide"), w, c, s, mask)
    with pytest.raises(ValueError, match="aligned"):
        solve(wrong)
    wrong[0] = (month, model, w, c, s, [False, 0, True])
    with pytest.raises(ValueError, match="Boolean"):
        solve(wrong)
    wrong[0] = rows[0]
    wrong[1] = (GAP, None, 0, c, None, None)
    with pytest.raises(ValueError, match="Gap"):
        solve(wrong)


@pytest.mark.skipif(not HAS_INVERSE, reason="Released inverse responses require 0.0.22")
def test_all_masked_sites_keep_coefficient_results():
    rows = _rows([1, 1, 0])
    rows = [(*row[:-1], [True] * 3) if row[1] is not None else row for row in rows]
    result = solve(rows)
    assert result.active_ids == () and result.heights is None
    assert result.covariance() is None
    assert result.months[1].water is None
    for row in result.months:
        if row.anomaly is not None:
            assert row.water.heights is None
            np.testing.assert_array_equal(
                row.water.coefficients.observed_degrees, [False, False, True]
            )


@pytest.mark.skipif(not HAS_INVERSE, reason="Released inverse responses require 0.0.22")
@pytest.mark.parametrize("small", [0, 1, 2])
def test_opposing_shared_modes_retain_small_reference_contribution(small):
    values = np.roll([1, 1e16, -1e16], small)
    rows = []
    for i, value in enumerate(values):
        month, model, weight, c, s, mask = _row(i, 1)
        responses = {COMMON: np.array([0, 0, 0, 0, 0, value])[:, None]}
        rows.append(
            (
                month,
                model,
                weight,
                Quantity.from_responses(c.nominal, responses),
                s,
                mask,
            )
        )
    result = solve(rows)
    # One response of size 1 remains after cancelling equal opposite
    # effects. Each of the three months has weight 1/3.
    assert _response(result.reference_measurements[0], COMMON)[5] == 1 / 3
    anomaly = result.months[small].anomaly
    assert _response(anomaly[0], COMMON)[5] == pytest.approx(2 / 3, abs=2e-16, rel=0)
