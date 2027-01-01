from dataclasses import replace

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.numerics import Harmonics

from pygeoid.models import GlobalGravityModel
from pygeoid.models._model_pair import _ComparisonSpecification, _specified_pair


def test_spec():
    kw = dict(name="A", body="Earth", frame="F", tide_system="zero-tide")
    a = GlobalGravityModel(
        **kw,
        gm=8 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics([1, 2, 3], [0, 0, 4]),
    )
    b = GlobalGravityModel(
        **kw,
        gm=4 * u.m**3 / u.s**2,
        radius=1 * u.m,
        coefficients=Harmonics([2, 8, 12], [0, 0, 16]),
    )
    ell = Ellipsoid("X", "Earth", 3 * u.m, 0)
    s = _ComparisonSpecification(
        a.gm, a.radius, "Earth", "F", "zero-tide", "4pi", 0, 1, ell, (True, True)
    )
    _, original, (x, y) = _specified_pair(a, b, s, reference_ellipsoid=ell)
    assert original == (a, b)
    np.testing.assert_array_equal(x.coefficients.cosine, y.coefficients.cosine)
    with pytest.raises(ValueError):
        _specified_pair(
            a, b, replace(s, complete=(True, False)), reference_ellipsoid=ell
        )

    flags = [True, True]
    copied = replace(s, complete=flags)
    flags[1] = False
    assert copied.complete == (True, True)
    with pytest.raises(ValueError, match="ellipsoid"):
        _specified_pair(
            a,
            b,
            s,
            reference_ellipsoid=Ellipsoid(
                "X", "Earth", np.nextafter(3.0, 4.0) * u.m, 0
            ),
        )
    with pytest.raises(ValueError, match="degree|Degree"):
        _specified_pair(a, b, replace(s, max_degree=2), reference_ellipsoid=ell)
