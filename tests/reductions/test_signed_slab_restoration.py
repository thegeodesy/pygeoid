"""Static signed plane-slab bookkeeping, not a spherical terrain model.

The site axis represents co-located, synthetic observations at one epoch.
Height is positive outwards from the same fixed slab face; acceleration is
positive inwards. Following the ICGEM (2023) distinction between gravity
quantities, these are supplied anomalies, not absolute gravity or disturbances.
No geoid-height conversion, epoch adjustment or additional terrain term is
implicit in the slab operation.
"""

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.metrology import Quantity, Source

from pygeoid.estimation._slab_responses import _slab_responses
from pygeoid.reductions._topographic_slab import _topographic_slab

G = 6.6743e-11
ACC = u.m / u.s**2
RHO = u.kg / u.m**3
GU = u.m**3 / u.kg / u.s**2
K = 2 * np.pi * G
LAND, SUBMERGED = 2670, 1645
# Absolute tolerances in SI; the input fields are small anomalies, not 9.8 m/s².
NOMINAL_ATOL = 2e-18
RESPONSE_ATOL = 2e-19

H = np.array([-240.0, 120.0, 0.0, 80.0, -20.0, 45.0])
A = np.array([2.0, -3.0, 0.0, 4.0, -5.0, 6.0]) * 1e-4
MISSING = np.array([False, False, False, True, False, True])
DENSITY = np.array([SUBMERGED, LAND, LAND, LAND, SUBMERGED, LAND])
SLAB = K * H * DENSITY
SLAB[MISSING] = 0


def _slab(a, h, missing, restore, **changes):
    options = dict(
        land_density=LAND * RHO,
        submerged_density=SUBMERGED * RHO,
        gravitational_constant=G * GU,
        mask=missing,
        restore=restore,
    )
    return _topographic_slab(a, h, **(options | changes))


@pytest.mark.parametrize("order", [np.arange(6), np.array([4, 3, 0, 5, 2, 1])])
@pytest.mark.parametrize("first_restore", [False, True])
def test_signed_nominal_inverse_and_reordering(order, first_restore):
    a, h, mask, term = (array[order] for array in (A, H, MISSING, SLAB))
    sign = 1 if first_restore else -1

    # Independently check each intermediate, not just an inverse pair (which
    # would also pass if both operations used the wrong signs or twice S).
    first, valid = _slab((a * ACC).to(u.mGal), (h * u.m).to(u.km), mask, first_restore)
    actual = first.nominal.m_as(ACC)
    np.testing.assert_array_equal(valid, ~mask)
    np.testing.assert_allclose(actual, a + sign * term, atol=NOMINAL_ATOL, rtol=0)
    np.testing.assert_array_equal(actual[mask], (a * ACC).to(u.mGal).m_as(ACC)[mask])
    np.testing.assert_allclose(actual - a, sign * term, atol=NOMINAL_ATOL, rtol=0)
    assert np.all(sign * (actual - a)[(h < 0) & ~mask] < 0)
    assert np.all(sign * (actual - a)[(h > 0) & ~mask] > 0)
    np.testing.assert_array_equal(actual[(h == 0) & ~mask], a[(h == 0) & ~mask])

    back, back_valid = _slab(first, h * u.m, mask, not first_restore)
    np.testing.assert_array_equal(back_valid, valid)
    np.testing.assert_allclose(back.nominal.m_as(ACC), a, atol=NOMINAL_ATOL, rtol=0)


def test_shared_height_and_density_modes_are_signed_and_applied_once():
    # One shared latent source across anomaly, height and density. A second
    # source belongs only to the field. Masked inputs intentionally nonzero.
    source, field_only = Source("joint slab mode", True), Source("field only", True)
    dh = np.array([3.0, -2.0, 0.0, 9.0, -4.0, 8.0])
    dr = np.array([-5.0, 7.0, 3.0, 8.0, -5.0, 6.0])
    da = np.array([2.0, -1.0, 3.0, 4.0, 1.0, 5.0]) * 1e-5
    fa = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]) * 1e-6
    anomaly = Quantity.from_responses(
        A * ACC, {source: da[:, None], field_only: fa[:, None]}
    )
    height = Quantity.from_responses(H * u.m, {source: dh[:, None]})
    # Independent analytical first derivative of A - K*rho*h.
    height_term = np.where(MISSING, 0, K * DENSITY * dh)
    density_term = np.where(MISSING, 0, K * H * dr)
    height_removed, valid = _slab(anomaly, height, MISSING, False)
    response = height_removed.responses[source].toarray()[:, 0]
    np.testing.assert_allclose(response, da - height_term, atol=RESPONSE_ATOL, rtol=0)
    np.testing.assert_allclose(
        height_removed.responses[field_only].toarray()[:, 0],
        fa,
        atol=RESPONSE_ATOL,
        rtol=0,
    )

    # The extension takes existing signed acceleration responses (height
    # already applied). It must append density once, not reapply height.
    existing = {source: response * ACC, field_only: fa * ACC}
    options = dict(
        gravitational_constant=G * GU,
        density_responses={source: dr * RHO},
        missing=MISSING,
    )
    removed = _slab_responses(H * u.m, existing=existing, restore=False, **options)
    expected = np.where(MISSING, 0, da - height_term - density_term)
    nominal_mode = removed[source].m_as(ACC)
    np.testing.assert_allclose(nominal_mode, expected, atol=RESPONSE_ATOL, rtol=0)
    np.testing.assert_array_equal(nominal_mode[MISSING], 0)
    np.testing.assert_array_equal(
        removed[field_only].m_as(ACC), np.where(MISSING, 0, fa)
    )
    # A signed cross-covariance, not merely standard deviations.
    assert expected[0] * expected[1] < 0
    np.testing.assert_allclose(
        np.outer(nominal_mode, nominal_mode),
        np.outer(expected, expected),
        atol=2e-25,
        rtol=5e-14,
    )

    density_back = _slab_responses(H * u.m, existing=removed, restore=True, **options)
    np.testing.assert_allclose(
        density_back[source].m_as(ACC),
        np.where(MISSING, 0, da - height_term),
        atol=RESPONSE_ATOL,
        rtol=0,
    )
    # Restore height and nominal once too; no source is recreated with a new ID.
    restored, back_valid = _slab(height_removed, height, MISSING, True)
    np.testing.assert_array_equal(back_valid, valid)
    np.testing.assert_allclose(restored.nominal.m_as(ACC), A, atol=NOMINAL_ATOL, rtol=0)
    np.testing.assert_allclose(
        restored.responses[source].toarray()[:, 0], da, atol=RESPONSE_ATOL, rtol=0
    )

    # Both density and height corrections have a nonzero shared source on the
    # valid sites. Rebuild the combined restored response without resetting
    # the density contribution between steps.
    combined = Quantity.from_responses(
        height_removed.nominal,
        {key: value.m_as(ACC)[:, None] for key, value in density_back.items()},
    )
    total_back, _ = _slab(combined, height, MISSING, True)
    np.testing.assert_allclose(
        total_back.responses[source].toarray()[:, 0],
        np.where(MISSING, 0, da),
        atol=RESPONSE_ATOL,
        rtol=0,
    )


def test_uncertain_zero_boundary_and_masked_gap():
    a = np.zeros(3) * ACC
    h = Quantity(np.array([0.0, -1.0, 0.0]) * u.m, uncertainty=[0.0, 2.0, 3.0])
    masked, valid = _slab(a, h, [False, False, True], False)
    np.testing.assert_array_equal(valid, [True, True, False])
    np.testing.assert_allclose(
        masked.uncertainty.std.m_as(ACC),
        [0, K * SUBMERGED * 2, 0],
        atol=RESPONSE_ATOL,
        rtol=0,
    )
    with pytest.raises(ValueError, match="zero height"):
        _slab(a, h, [False, False, False], False)
    equal, _ = _slab(a, h, [False, False, False], True, submerged_density=LAND * RHO)
    np.testing.assert_allclose(
        equal.uncertainty.std.m_as(ACC),
        K * LAND * np.array([0, 2, 3]),
        atol=RESPONSE_ATOL,
        rtol=0,
    )
    gap, gap_valid = _slab(a, [1, -1, 999] * u.m, [False, False, True], False)
    np.testing.assert_array_equal(gap_valid, [True, True, False])
    np.testing.assert_allclose(
        gap.nominal.m_as(ACC),
        K * np.array([-LAND, SUBMERGED, 0]),
        atol=NOMINAL_ATOL,
        rtol=0,
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"mask": [False]},
        {"mask": np.arange(6)},
        {"restore": 1},
        {"land_density": -1 * RHO},
    ],
)
def test_invalid_nominal_inputs(changes):
    options = dict(
        land_density=LAND * RHO,
        submerged_density=SUBMERGED * RHO,
        gravitational_constant=G * GU,
        mask=MISSING,
        restore=False,
    )
    with pytest.raises(ValueError):
        _topographic_slab(A * ACC, H * u.m, **(options | changes))


def test_invalid_aligned_response():
    with pytest.raises(ValueError, match="response shape"):
        _slab_responses(
            H * u.m,
            gravitational_constant=G * GU,
            existing={},
            density_responses={"joint": [1, 2] * RHO},
            missing=MISSING,
            restore=False,
        )
