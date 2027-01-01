import numpy as np
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.estimation._spectrum_responses import _paired_responses
from pygeoid.models import GlobalGravityModel


def test_shared():
    kw = dict(
        name="X",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
    )
    h = Harmonics([1, 2, 3], [0, 0, 4])
    z = Harmonics([0] * 3, [0] * 3)
    a = GlobalGravityModel(**kw, coefficients=h)
    b = GlobalGravityModel(**kw, coefficients=z)
    cov = np.array([[2, 0.5], [0.5, 3.0]])
    out = _paired_responses(a, b, [h, h], [h, z], cov, complete=True)
    J = np.array([[0, 2], [0, 58.0]])
    np.testing.assert_array_equal(out["power_response"], J)
    np.testing.assert_allclose(out["power_variance"], np.diag(J @ cov @ J.T))

    out = _paired_responses(
        a.select(min_degree=1),
        b.select(min_degree=1),
        [h, z],
        [z, h],
        cov,
        complete=True,
    )
    J = np.array([[58.0, -58.0]])
    np.testing.assert_array_equal(out["degree"], [1])
    np.testing.assert_array_equal(out["power_response"], J)
    np.testing.assert_allclose(
        out["power_variance"], np.diag(J @ cov @ J.T), rtol=3e-15
    )
    with np.testing.assert_raises_regex(ValueError, "Singular"):
        _paired_responses(a, a, [h, h], [z, z], cov, complete=True)
