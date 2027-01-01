import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models import GlobalGravityModel
from pygeoid.models._degree_filter import _degree_filter
from pygeoid.models._degree_taper import _degree_taper
from pygeoid.models._gaussian_width import _gaussian_width


def test_filter():
    model = GlobalGravityModel(
        name="X",
        body="Earth",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        tide_system=None,
        coefficients=Harmonics([1, 2, 3], [0, 0, -4]),
        errors={"formal": Harmonics([1] * 3, [0, 0, 2])},
    )
    out = _degree_filter(model, [0, 1], [1, -0.5], complete=True)
    np.testing.assert_array_equal(out.coefficients.cosine, [1, -1, -1.5])
    np.testing.assert_array_equal(out.errors["formal"].cosine, [1, 0.5, 0.5])
    assert out.coefficients.sine[-1] == 2
    n, w = _degree_taper(0, 1, cutoff=0, transition_width=0)
    filtered = _degree_filter(model, n, w, complete=True)
    assert filtered.degree == 1 and filtered.coefficients.cosine.tolist() == [1, 0, 0]
    _, w = _gaussian_width(n, 0 * u.rad, definition="6sigma")
    np.testing.assert_array_equal(
        _degree_filter(model, n, w, complete=True).coefficients.cosine,
        model.coefficients.cosine,
    )
    with pytest.raises(ValueError):
        _degree_filter(model, [1, 0], w, complete=True)


def test_integer_minimum_and_dimensioned_labels():
    m = GlobalGravityModel(
        name="M",
        body="Earth",
        tide_system=None,
        gm=1 * u.m**3 / u.s**2,
        radius=1 * u.m,
        coefficients=Harmonics([1], [0]),
        errors={"formal": Harmonics([1], [0])},
    )
    out = _degree_filter(m, [0], np.array([-128], dtype=np.int8), complete=True)
    assert out.coefficients.cosine[0] == -128
    assert out.errors["formal"].cosine[0] == 128
    with pytest.raises(ValueError):
        _degree_filter(m, [0] * u.m, [1], complete=True)
