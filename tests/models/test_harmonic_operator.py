import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models import GlobalGravityModel
from pygeoid.models._filter_operator import _harmonic_operator


def test_operator():
    h = Harmonics([1, 2, 3], [0, 0, 4])
    m = GlobalGravityModel(
        name="X",
        body="Earth",
        tide_system=None,
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=h,
        errors={"formal": Harmonics([1, 1, 1], [0, 0, 1])},
    )
    keys = [("S", 1, 1), ("C", 0, 0), ("C", 1, 1), ("C", 1, 0)]
    A = np.eye(4)
    A[0, 1] = 2
    A[1, 3] = -1
    kw = dict(
        ordering=keys,
        source="synthetic",
        prior_filter=None,
        modes={"shared": h},
        complete=True,
    )
    out, modes, ident = _harmonic_operator(m, A, **kw)
    np.testing.assert_array_equal(out.coefficients.cosine, [-1, 2, 3])
    assert out.coefficients.sine[2] == 6 and not out.errors
    np.testing.assert_array_equal(modes["shared"].sine, out.coefficients.sine)
    with pytest.raises(ValueError):
        _harmonic_operator(m, A, **(kw | {"prior_filter": ident}))
    with pytest.raises(ValueError):
        _harmonic_operator(m, A, **(kw | {"ordering": set(keys)}))
    with pytest.raises(ValueError):
        _harmonic_operator(
            m.select(min_degree=1),
            np.eye(3),
            **(kw | {"ordering": [keys[0], *keys[2:]]}),
        )
