import numpy as np
import pytest
from thegeodesy import earth, u
from thegeodesy.numerics import Harmonics

from pygeoid.models import GlobalGravityModel
from pygeoid.models._water_height import _water_height


def test_fixed_degree_two_load_under_reference_change():
    # Positive height at a spherical physical load radius a=2 m.
    # With rho=1, mean rho=3 and k'_2=-1/2, the matched-sphere
    # dimensionless degree-two factor is 3*rho*(1+k)/(5*a*mean_rho)=1/20.
    height = Harmonics([0, 0, 0, 0, 4, 0], [0, 0, 0, 0, -6, 0])
    expected_c = np.array([0, 0, 0, 0, 0.2, 0])
    expected_s = np.array([0, 0, 0, 0, -0.3, 0])
    old = GlobalGravityModel(
        name="Synthetic",
        body="Earth",
        frame="CE",
        tide_system="zero-tide",
        gm=8 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics(expected_c, expected_s),
    )
    # GM decreases by two; R expands by two. Preserve GM*R^2*C:
    # C_new = C_old/2, not a new physical load at the expanded radius.
    changed = old.with_reference(gm=4 * u.m**3 / u.s**2, radius=4 * u.m)
    np.testing.assert_allclose(
        changed.coefficients.cosine, expected_c / 2, rtol=2e-15, atol=0
    )
    np.testing.assert_allclose(
        changed.coefficients.sine, expected_s / 2, rtol=2e-15, atol=0
    )
    assert old.with_reference(gm=old.gm, radius=old.radius) is old
    restored = changed.with_reference(gm=old.gm, radius=old.radius)
    np.testing.assert_allclose(
        restored.coefficients.cosine, expected_c, rtol=2e-15, atol=0
    )
    np.testing.assert_allclose(
        restored.coefficients.sine, expected_s, rtol=2e-15, atol=0
    )
    options = dict(
        frame="CE",
        normalisation="4pi",
        radius=old.radius,
        mean_density=3 * u.kg / u.m**3,
        density=1 * u.kg / u.m**3,
        k_prime=[0, 0, -0.5],
        degree_zero="exclude",
        degree_one="exclude",
    )
    inverse_options = dict(reference_identity="synthetic reference", complete=True)
    if not hasattr(earth, "inverse_surface_load_coefficients"):
        with pytest.raises(NotImplementedError, match="0.0.22"):
            _water_height(restored, **options, **inverse_options)
        return

    forward = earth.surface_load_coefficients(height, **options)
    np.testing.assert_allclose(forward.cosine, expected_c, rtol=2e-15, atol=0)
    np.testing.assert_allclose(forward.sine, expected_s, rtol=2e-15, atol=0)
    # The matched-sphere inverse rejects the unchanged load radius against
    # altered expansion radius. Restore both original constants explicitly.
    with pytest.raises(ValueError, match="matching"):
        _water_height(changed, **options, **inverse_options)
    identity, recovered = _water_height(restored, **options, **inverse_options)
    assert identity == "synthetic reference"
    np.testing.assert_allclose(recovered.cosine, height.cosine, rtol=2e-15, atol=0)
    np.testing.assert_allclose(recovered.sine, height.sine, rtol=2e-15, atol=0)
