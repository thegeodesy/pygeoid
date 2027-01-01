from dataclasses import replace

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models import GlobalGravityModel, ModelSource
from pygeoid.models._model_pair import _align_pair


def test_alignment():
    a = GlobalGravityModel(
        name="A",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4e14 * u.m**3 / u.s**2,
        radius=6e6 * u.m,
        coefficients=Harmonics([1, 2, 3], [0, 0, -4]),
        source=ModelSource("a", "a" * 64),
    )
    b = replace(
        a,
        name="B",
        gm=2e14 * u.m**3 / u.s**2,
        radius=3e6 * u.m,
        coefficients=Harmonics([2, 8, 12], [0, 0, -16]),
        source=ModelSource("b", "b" * 64),
    )
    kw = dict(
        min_degree=1, max_degree=1, gm=a.gm, radius=a.radius, complete=(True, True)
    )
    x, y = _align_pair(a, b, **kw)
    np.testing.assert_array_equal(x.coefficients.cosine, y.coefficients.cosine)
    np.testing.assert_array_equal(x.coefficients.sine, y.coefficients.sine)
    assert x.source is a.source and y.source is b.source and x.first_degree == 1
    assert _align_pair(b, a, **kw)[0].source is b.source
    with pytest.raises(ValueError):
        _align_pair(a, replace(b, frame=None), **kw)
    with pytest.raises(ValueError):
        _align_pair(a, b, **(kw | {"complete": (True, False)}))


def test_support_requires_explicit_booleans():
    m = GlobalGravityModel(
        name="M",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=1 * u.m**3 / u.s**2,
        radius=1 * u.m,
        coefficients=Harmonics([1], [0]),
    )
    for flags in [(1, 1), (True, np.array([True]))]:
        with pytest.raises(ValueError, match="support"):
            _align_pair(
                m,
                m,
                min_degree=0,
                max_degree=0,
                gm=m.gm,
                radius=m.radius,
                complete=flags,
            )
