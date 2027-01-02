import numpy as np
import pytest
from thegeodesy import earth, u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.metrology import Quantity, Source
from thegeodesy.numerics import Harmonics

from pygeoid.estimation._water_basin import _water_basin
from pygeoid.estimation._water_reference import _water_reference
from pygeoid.models import GravityModel

CELLS = ("cosine", "sine", "pole")
MONTHS = ((2024, 2), (2024, 4), (2024, 5), (2024, 6))
GAP = (2024, 3)
MASKS = np.array(
    [[False, False, False], [False, False, True], [True, True, False], [True] * 3]
)
LOVE = Source("shared Love", True)
DENSITY = Source("shared density", True)
GRAVITY = Source("gravity epochs", True)
UNKNOWN = Source("unevaluated reference", False)
# One independent direction per monthly coefficient solution, reused after
# reference subtraction. All arrays describe dimensionless coefficients.
COEFF = np.array([[2, 1], [4, -1], [8, 2], [0, 3]]) * 1e-3
DC = np.eye(4) * 1e-4
DS = np.diag([2, -3, 1, 4]) * 1e-4
BASE = np.array([0.5, 0.5, 0, 0])
BASIS = np.array([[np.sqrt(15) / 2, 0], [0, np.sqrt(15) / 2], [0, 0]])
KW = dict(
    reference_identity="Feb-Apr",
    cell_ids=CELLS,
    minimum_coverage=0.5,
    policy="monthly",
)


def _oracle():
    # Independent C22/S22 calculation on a sphere: a=2 m, mean density
    # 3 kg m^-3, water density 1 kg m^-3, k'_2=-0.5. Factor is 20 m.
    # P22 at equator is sqrt(15)/2; it is zero at the pole.
    # dF/F = -dk/(1+k) - drho/rho for the inverse factor.
    anomaly = COEFF - BASE @ COEFF
    delta = np.stack((DC - BASE @ DC, DS - BASE @ DS), axis=1)
    height = 20 * (anomaly @ BASIS.T)
    gravity = 20 * np.einsum("sc,mck->msk", BASIS, delta)
    love = -height * 0.03125 / 0.5
    density = -height * 0.0625
    return height, np.concatenate(
        (gravity, love[..., None], density[..., None]), axis=2
    )


def _explicit_rows(*, unknown=False):
    height, matrix = _oracle()
    rows = []
    for month, h, m, mask in zip(MONTHS, height, matrix, MASKS, strict=True):
        p = None
        if not mask.all():
            responses = {
                GRAVITY: m[~mask, :4] * 1000,
                LOVE: m[~mask, 4:5] * 1000,
                DENSITY: m[~mask, 5:6] * 1000,
            }
            if unknown:
                responses[UNKNOWN] = np.ones((np.count_nonzero(~mask), 1))
            p = Quantity.from_responses(h[~mask] * 1000 * u.mm, responses)
        rows.append((month, KW["reference_identity"], CELLS, p, mask))
    rows.insert(1, (GAP, KW["reference_identity"], CELLS, None, None))
    return rows


def _solve(rows, **override):
    # Fixed effective cell areas 1:2:1, with threshold exactly 1/2.
    return _water_basin(rows, [2, 2, 2] * u.km**2, [0.5, 1, 0.5], **(KW | override))


def _check(result, weights):
    height, matrix = _oracle()
    # Independent area matrix multiplication: no package-derived weights.
    expected = np.einsum("ms,ms->m", weights, height[:2])
    responses = np.einsum("ms,msk->mk", weights, matrix[:2])
    # Sub-decimetre fields and <2 cm response magnitudes: a 2e-16 m
    # absolute tolerance allows several binary64 operations and unit
    # conversion. Covariance tolerances account for products and summation.
    np.testing.assert_allclose(
        result.heights.nominal.m_as(u.m), expected, rtol=0, atol=2e-16
    )
    for source, ref in [
        (GRAVITY, responses[:, :4]),
        (LOVE, responses[:, 4:5]),
        (DENSITY, responses[:, 5:6]),
    ]:
        np.testing.assert_allclose(
            result.heights.responses[source].toarray(), ref, atol=2e-16, rtol=0
        )
    expected_cov = responses @ responses.T
    np.testing.assert_allclose(
        result.covariance(known_only=True).m_as(u.m**2),
        expected_cov,
        atol=2e-18,
        rtol=0,
    )
    assert expected_cov[0, 1] < 0
    # Shared raw reference errors enter both months with opposite signs,
    # rather than independent monthly variances.
    assert (responses[0, :4] @ responses[1, :4]) < 0


def test_explicit_monthly_samples_and_support():
    result = _solve(_explicit_rows())
    _check(result, np.array([[1 / 4, 2 / 4, 1 / 4], [1 / 3, 2 / 3, 0]]))
    assert result.months == MONTHS[:2]
    assert result.reference_identity == KW["reference_identity"]
    assert result.cell_ids == CELLS
    assert tuple(result.monthly) == (MONTHS[0], GAP, *MONTHS[1:])
    assert result.monthly[GAP] is None
    assert result.masks[GAP] is None
    assert result.monthly[MONTHS[2]][0] is None
    assert result.monthly[MONTHS[2]][1] == 1 / 4
    assert result.monthly[MONTHS[3]][1] == 0
    assert result.masks[MONTHS[3]] == (True, True, True)
    assert result.diagnosis[MONTHS[2]][0] == "insufficient coverage"
    assert result.diagnosis[GAP][0] == "missing month"
    assert result.diagnosis[MONTHS[2]][1].m_as(u.km**2) == 3
    np.testing.assert_array_equal(result.monthly[MONTHS[0]][3], [1 / 4, 2 / 4, 1 / 4])
    # Common support of the two adequately observed months.
    common = _solve(_explicit_rows()[:3], policy="intersection")
    _check(common, np.array([[1 / 3, 2 / 3, 0]] * 2))
    assert common.monthly[MONTHS[0]][1] == common.monthly[MONTHS[1]][1] == 0.75
    absent = _solve(_explicit_rows(), policy="intersection")
    assert absent.months == () and absent.covariance() is None
    assert absent.monthly[MONTHS[0]][1] == 0
    assert _solve([_explicit_rows()[1]]).covariance() is None


def test_unknown_modes_and_invalid_identity():
    rows = _explicit_rows(unknown=True)
    result = _solve(rows)
    assert UNKNOWN in result.heights.responses
    with pytest.raises(ValueError, match="[Uu]nknown"):
        result.covariance()
    _check(result, np.array([[1 / 4, 2 / 4, 1 / 4], [1 / 3, 2 / 3, 0]]))
    # At the exact threshold the quarter-covered month is valid; a
    # measured zero at the pole must remain distinct from a gap.
    quarter = _solve(_explicit_rows(), minimum_coverage=0.25)
    assert quarter.months == MONTHS[:3]
    assert quarter.heights.nominal.m_as(u.m)[2] == 0
    assert quarter.covariance().m_as(u.m**2)[2, 2] == 0
    month, ref, ids, q, mask = rows[0]
    for bad in (
        (month, "different", ids, q, mask),
        (month, ref, ids[::-1], q, mask),
        (month, ref, ids, q, [True, False, False]),
        (month, ref, ids, q, [0, 0, 0]),
        (month, ref, ids, q, None),
        (month, ref, ids, q, [True] * 3),
    ):
        with pytest.raises((ValueError, TypeError)):
            _solve([bad])
    with pytest.raises(ValueError, match="Duplicate"):
        _solve([rows[0], rows[0]])


@pytest.mark.skipif(
    not hasattr(earth, "surface_load_coefficient_responses"),
    reason="Existing inverse-load evaluation requires thegeodesy 0.0.22",
)
def test_existing_monthly_reference_into_basin():
    raw_rows = []
    for i, month in enumerate(MONTHS):
        c = np.r_[np.zeros(5), COEFF[i, 0]]
        s = np.r_[np.zeros(5), COEFF[i, 1]]
        cm = np.vstack((np.zeros((5, 4)), DC[i]))
        sm = np.vstack((np.zeros((5, 4)), DS[i]))
        model = GravityModel(
            name=str(month),
            body="Earth",
            frame="CE",
            tide_system="zero-tide",
            gm=8 * u.m**3 / u.s**2,
            radius=2 * u.m,
            coefficients=Harmonics(c, s),
        )
        raw_rows.append(
            (
                month,
                model,
                BASE[i],
                Quantity.from_responses(c * u.dimensionless, {GRAVITY: cm}),
                Quantity.from_responses(s * u.dimensionless, {GRAVITY: sm}),
                MASKS[i],
            )
        )
    raw_rows.insert(1, (GAP, None, 0, None, None, None))
    reference = _water_reference(
        raw_rows,
        [0, 0, 90] * u.deg,
        [0, 45, 0] * u.deg,
        reference_identity=KW["reference_identity"],
        complete=True,
        gap_policy="skip",
        k_prime=Quantity.from_responses(
            [0, 0, -0.5] * u.dimensionless, {LOVE: [[0], [0], [0.03125]]}
        ),
        sphere=Ellipsoid("sphere", "Earth", 2 * u.m, 0),
        mean_density=3 * u.kg / u.m**3,
        density=Quantity.from_responses(1 * u.kg / u.m**3, {DENSITY: [[0.0625]]}),
        frame="CE",
        normalisation="4pi",
        degree_zero="exclude",
        degree_one="exclude",
        observed_degrees=[True, True, True],
        ids=CELLS,
        block_size=1,
    )
    # Caller retains the existing monthly water samples, reference and
    # active site order. No independent inverse is invoked by the basin.
    rows = [
        (item.month, reference.reference_identity, CELLS, None, None)
        if item.water is None
        else (
            item.month,
            reference.reference_identity,
            item.water.ids,
            item.water.heights,
            item.water.mask,
        )
        for item in reference.months
    ]
    result = _solve(rows)
    _check(result, np.array([[1 / 4, 2 / 4, 1 / 4], [1 / 3, 2 / 3, 0]]))
