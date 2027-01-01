import numpy as np
import pytest
from thegeodesy import earth, u
from thegeodesy.numerics import Harmonics

from pygeoid.models import GravityModel
from pygeoid.models._water_field import _water_field


def test_load():
    m = GravityModel(
        name="A",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=8 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics([1, 0, 0, 0, 0, 1], [0] * 6),
    )
    kw = dict(
        reference_identity="ref",
        complete=True,
        frame="F",
        normalisation="4pi",
        radius=m.radius,
        mean_density=3 * u.kg / u.m**3,
        density=1 * u.kg / u.m**3,
        k_prime=[0, 0, -0.5],
        degree_zero="include",
        degree_one="exclude",
        ids=("a", "b"),
        mask=[False, False],
        block_size=1,
    )
    if not hasattr(earth, "inverse_surface_load_coefficients"):
        with pytest.raises(NotImplementedError):
            _water_field(m, [0, 90] * u.deg, [0, 0] * u.deg, **kw)
        return
    identity, ids, v, mask = _water_field(m, [0, 90] * u.deg, [0, 0] * u.deg, **kw)
    np.testing.assert_allclose(
        v.magnitude, [2 + 20 * np.sqrt(15) / 2, 2], atol=1e-13, rtol=0
    )
    assert identity == "ref"
    with pytest.raises(ValueError):
        _water_field(m, [0, 90] * u.deg, [0, 0] * u.deg, **(kw | dict(ids=("", "b"))))
