import numpy as np
from thegeodesy import u
from thegeodesy.fields import FieldSites
from thegeodesy.geometry import Ellipsoid, paired_sites
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch

from pygeoid.models import GlobalGravityModel
from pygeoid.models._site_observables import _site_observables


def test_local():
    m = GlobalGravityModel(
        name="X",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics([1], [0]),
    )
    p = paired_sites(
        ["a", "b"],
        [0, 90] * u.deg,
        [30, 30] * u.deg,
        [0, 0] * u.m,
        ellipsoid=Ellipsoid("S", "Earth", 2 * u.m, 0),
        frame="F",
        epoch=Epoch(2451545, scale="tt"),
    )
    sites = FieldSites(dict(zip(("a", "b"), p)))
    potential, rows, missing = _site_observables(
        m,
        sites,
        omega=0.5 * u.rad / u.s,
        tide_system="zero-tide",
        mask=[False, True],
        pole_longitudes={"b": 30 * u.deg},
    )
    np.testing.assert_allclose(rows[0][2].magnitude, [0, 0, 1], atol=1e-14)
    np.testing.assert_allclose(rows[0][3].magnitude, [0, 0, -0.5], atol=1e-14)
    assert rows[1][1]
    assert potential.values.nominal.magnitude[0] == 2
    assert missing.tolist() == [False, True]

    with np.testing.assert_raises(ValueError):
        _site_observables(
            m,
            sites,
            omega=-0.5 * u.rad / u.s,
            tide_system="zero-tide",
            mask=[False, True],
            pole_longitudes={"b": 30 * u.deg},
        )
