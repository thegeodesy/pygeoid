import numpy as np
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models import GlobalGravityModel
from pygeoid.models._degree_filter import _model_filters


def test_filters():
    m = GlobalGravityModel(
        name="X",
        body="Earth",
        tide_system=None,
        gm=8 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics([1] * 6, [0] * 6),
        errors={"formal": Harmonics([2] * 6, [0] * 6)},
    )
    kw = dict(
        cutoff=0,
        transition_width=2,
        gaussian_length=6 * u.rad,
        definition="6sigma",
        gaussian_radius=None,
        complete=True,
    )
    n, f, out = _model_filters(m, **kw, truncate=False)
    expected = [1, 0.75**2 * np.exp(-0.5), 0]
    np.testing.assert_allclose(f, expected, rtol=1e-15)
    np.testing.assert_allclose(
        out.coefficients.cosine, np.repeat(expected, [1, 2, 3]), rtol=1e-15
    )
    np.testing.assert_allclose(
        out.errors["formal"].cosine, 2 * out.coefficients.cosine, rtol=1e-15
    )
    _, _, hard = _model_filters(m, **(kw | {"transition_width": 0}), truncate=True)
    assert hard.degree == 0

    selected = m.select(min_degree=1)
    arg = kw | dict(
        cutoff=1,
        transition_width=1,
        gaussian_length=12 * u.m,
        gaussian_radius=2 * u.m,
        truncate=False,
    )
    _, _, once = _model_filters(selected, **arg)
    _, _, twice = _model_filters(once, **arg)
    np.testing.assert_allclose(
        twice.coefficients.cosine, [0, np.exp(-1), np.exp(-1), 0, 0, 0], rtol=2e-15
    )


def test_truncate_widens_integer_degrees():
    size = 131 * 132 // 2
    m = GlobalGravityModel(
        name="X",
        body="Earth",
        tide_system=None,
        gm=8 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics(np.ones(size), np.zeros(size)),
    )
    _, _, out = _model_filters(
        m,
        cutoff=np.int8(120),
        transition_width=np.int8(10),
        gaussian_length=0 * u.rad,
        definition="6sigma",
        gaussian_radius=None,
        complete=True,
        truncate=True,
    )
    assert out.degree == 130
