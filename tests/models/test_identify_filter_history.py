import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models import GravityModel
from pygeoid.models._filter_history import _filter_history


def test_explicit_operator():
    h = Harmonics([1, 2, 3], [0, 0, 4])
    m = GravityModel(
        name="M",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=1 * u.m**3 / u.s**2,
        radius=1 * u.m,
        coefficients=h,
    )
    keys = (("C", 0, 0), ("C", 1, 0), ("C", 1, 1), ("S", 1, 1))
    matrix = np.eye(4)
    matrix[0, 1] = 2
    kw = dict(
        centre="CSR",
        release="RL06",
        degree=60,
        product="raw",
        identity="synthetic",
        expected_identity="synthetic",
        ordering=keys,
        operator_ordering=keys,
        modes={"shared": h},
        complete=True,
        prior=(),
    )
    r, response, identity = _filter_history(m, matrix, **kw)
    assert (
        r.coefficients.cosine.tolist() == [5, 2, 3]
        and response["shared"].cosine[0] == 5
    )
    with pytest.raises(ValueError):
        _filter_history(m, matrix, **(kw | dict(product="DDK1")))
    with pytest.raises(ValueError):
        _filter_history(m, matrix, **(kw | dict(operator_ordering=keys[::-1])))
    assert (
        _filter_history(m, matrix, **(kw | dict(ordering=iter(keys))))[
            0
        ].coefficients.cosine[0]
        == 5
    )
    with pytest.raises(ValueError):
        _filter_history(m, matrix, **(kw | dict(degree=60.0)))
