import numpy as np
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models import GlobalGravityModel
from pygeoid.models._difference_spectrum import _difference_spectrum


def test_difference():
    kw = dict(
        name="A",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=8 * u.m**3 / u.s**2,
        radius=2 * u.m,
    )
    a = GlobalGravityModel(**kw, coefficients=Harmonics([1, 2, 3], [0, 0, 4]))
    b = GlobalGravityModel(**kw, coefficients=Harmonics([1, -2, -3], [0, 0, -4]))
    for x, y in ((a, b), (b, a)):
        d = _difference_spectrum(
            x,
            y,
            min_degree=0,
            max_degree=1,
            gm=a.gm,
            radius=a.radius,
            complete=(True, True),
            evaluation_radius=4 * u.m,
        )
        np.testing.assert_allclose(d.difference, [0, 116], rtol=1e-15)
        np.testing.assert_allclose(d.cross, [1, -29], rtol=1e-15)
        np.testing.assert_allclose(d.potential.magnitude, [0, np.sqrt(116)], rtol=1e-15)
        np.testing.assert_allclose(
            d.radial.magnitude, [0, np.sqrt(116) / 2], rtol=1e-15
        )


def test_residual_before_physical_scaling():
    # Individual physical amplitudes overflow although the difference fits.
    kw = dict(
        name="X",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=1e166 * u.m**3 / u.s**2,
        radius=1 * u.m,
    )
    c = 1e150
    m, n = (
        GlobalGravityModel(**kw, coefficients=Harmonics([v], [0]))
        for v in (c, np.nextafter(c, np.inf))
    )
    d = _difference_spectrum(
        m,
        n,
        min_degree=0,
        max_degree=0,
        gm=m.gm,
        radius=m.radius,
        complete=(True, True),
        evaluation_radius=m.radius,
    )
    assert d.potential.m_as(u.m**2 / u.s**2)[0] == np.spacing(c) * 1e166
