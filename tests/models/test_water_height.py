import numpy as np
import pytest
from thegeodesy import earth, u
from thegeodesy.numerics import Harmonics

from pygeoid.models import GlobalGravityModel
from pygeoid.models._water_height import _water_height


def test_inverse():
    model = GlobalGravityModel(
        name="A",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=8 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics([1, 0, 0, 0, 2, 0], [0, 0, 0, 0, -3, 0]),
    )
    kw = dict(
        reference_identity="ref",
        complete=True,
        frame="F",
        normalisation="4pi",
        radius=model.radius,
        mean_density=3 * u.kg / u.m**3,
        density=1 * u.kg / u.m**3,
        k_prime=[0, 0, -0.5],
        degree_zero="include",
        degree_one="exclude",
    )
    if not hasattr(earth, "inverse_surface_load_coefficients"):
        with pytest.raises(NotImplementedError, match="0.0.22"):
            _water_height(model, **kw)
        return
    name, h = _water_height(model, **kw)
    assert name == "ref"
    np.testing.assert_allclose(h.cosine, [2, 0, 0, 0, 40, 0], rtol=2e-15)
    np.testing.assert_allclose(h.sine, [0, 0, 0, 0, -60, 0], rtol=2e-15)
    with pytest.raises(ValueError):
        _water_height(model, **(kw | {"k_prime": [0, 0, -1]}))
    with pytest.raises(ValueError):
        _water_height(model, **(kw | {"reference_identity": " "}))
