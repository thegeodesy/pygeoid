from uuid import UUID

import numpy as np
import pytest
from thegeodesy import earth, u
from thegeodesy.metrology import Quantity, Source
from thegeodesy.numerics import Harmonics, harmonic_index, harmonic_size

from pygeoid.models._load_support import _load_support


def _declarations():
    return dict(
        anomaly_observed=[True, True, False, True, True, True, True, True],
        reference_observed=[True, True, True, False, True, True, True, True],
        degree_transfer=[1, 1, 1, 1, 1, 0, 1, -0.5],
        k_prime=[0, 0, 0, 0, -1, 0, 0, 0.25],
        degree_zero="exclude",
        degree_one="exclude",
        reference_identity="matched reference",
    )


def test_distinct_nullspace_reasons_and_legitimate_zero():
    c = np.zeros(harmonic_size(7))
    s = c.copy()
    c[harmonic_index(7, 1)] = 12
    s[harmonic_index(7, 2)] = -3
    solution = Harmonics(c, s)
    options = _declarations()
    result = _load_support(solution, **options)
    assert result.solution is solution
    assert result.reference_identity == "matched reference"
    assert result.recoverable_degrees == (False,) * 6 + (True, True)
    assert result.reasons == (
        ("excluded low degree",),
        ("excluded low degree",),
        ("missing anomaly degree",),
        ("missing reference degree",),
        ("singular Love number",),
        ("zero transfer",),
        (),
        (),
    )
    # Independent triangular enumeration (not repeat/index arithmetic).
    keys = [(n, m) for n in range(8) for m in range(n + 1)]
    cm, sm = result.coefficient_masks()
    np.testing.assert_array_equal(cm, [n >= 6 for n, _ in keys])
    np.testing.assert_array_equal(sm, [n >= 6 and m != 0 for n, m in keys])
    np.testing.assert_array_equal(solution.cosine[cm], c[cm])
    assert not solution.cosine[harmonic_index(6, 0)]
    assert cm[harmonic_index(6, 0)]
    options["anomaly_observed"][6] = False
    cm[:] = False
    assert result.recoverable_degrees[6]
    assert result.coefficient_masks()[0][harmonic_index(6, 0)]


def test_exact_boundaries_and_overlapping_causes():
    options = _declarations()
    options["reference_observed"][2] = False
    options["degree_transfer"][2] = 0
    options["k_prime"][2] = -1
    options["degree_transfer"][6] = np.nextafter(0.0, 1.0)
    options["k_prime"][6] = np.nextafter(-1.0, 0.0)
    result = _load_support(Harmonics([0] * 36, [0] * 36), **options)
    assert result.reasons[2] == (
        "missing anomaly degree",
        "missing reference degree",
        "singular Love number",
        "zero transfer",
    )
    assert result.recoverable_degrees[6]
    # No degree-one record is invented for a degree-zero-only solution.
    r = _load_support(
        Harmonics([0], [0]),
        anomaly_observed=[True],
        reference_observed=[True],
        degree_transfer=[1],
        k_prime=[0],
        degree_zero="include",
        degree_one="exclude",
        reference_identity="ref",
    )
    assert r.recoverable_degrees == (True,)
    np.testing.assert_array_equal(r.coefficient_masks()[1], [False])


@pytest.mark.parametrize(
    "changes",
    [
        {"anomaly_observed": [1] * 8},
        {"reference_observed": [True] * 7},
        {"degree_transfer": [1] * 7 + [np.nan]},
        {"k_prime": [0] * 7 + [np.inf]},
        {"degree_transfer": np.ma.array([1] * 8, mask=False)},
        {"degree_zero": "guess"},
        {"reference_identity": ""},
    ],
)
def test_inconsistent_declarations_rejected(changes):
    with pytest.raises(ValueError):
        _load_support(Harmonics([0] * 36, [0] * 36), **(_declarations() | changes))


def test_nonzero_placeholder_is_not_silently_masked():
    c = np.zeros(36)
    c[harmonic_index(5, 0)] = 1
    with pytest.raises(ValueError, match="placeholders"):
        _load_support(Harmonics(c, [0] * 36), **_declarations())


def test_released_inverse_integration_and_signed_response():
    if not hasattr(earth, "surface_load_coefficient_responses"):
        pytest.skip("Published 0.0.20 does not expose the inverse-response API")
    options = _declarations()
    observed = [False] * 6 + [True, True]
    c = np.zeros(36)
    c[harmonic_index(7, 1)] = 0.5
    source = Source("shared", True, UUID(int=53))
    response = np.zeros((36, 1))
    response[harmonic_index(7, 1), 0] = -0.25
    measured = Quantity.from_responses(c * u.dimensionless, {source: response})
    solution = earth.surface_load_coefficient_responses(
        measured,
        np.zeros(36) * u.dimensionless,
        radius=2 * u.m,
        mean_density=3 * u.kg / u.m**3,
        density=1 * u.kg / u.m**3,
        k_prime=options["k_prime"],
        frame="CE",
        normalisation="4pi",
        degree_zero="exclude",
        degree_one="exclude",
        observed_degrees=observed,
        inverse=True,
    )
    result = _load_support(solution, **options)
    assert result.solution is solution
    assert result.recoverable_degrees == tuple(observed)
    # Independent inverse factor for degree 7 is 2*3*15/(3*1*1.25)=24 m.
    i = harmonic_index(7, 1)
    assert abs(solution.cosine.nominal.m_as(u.m)[i] - 12) <= 2e-14
    assert abs(solution.cosine.responses[source].toarray()[i, 0] + 6) <= 2e-14
    assert source in result.solution.cosine.responses
    options["degree_transfer"][6] = 0
    with pytest.raises(ValueError, match="disagrees"):
        _load_support(solution, **options)
    options["degree_transfer"][6] = 1
    bad = response.copy()
    bad[harmonic_index(5, 1), 0] = 1
    inconsistent = solution._replace(
        cosine=Quantity.from_responses(solution.cosine.nominal, {source: bad})
    )
    with pytest.raises(ValueError, match="signed responses"):
        _load_support(inconsistent, **options)
