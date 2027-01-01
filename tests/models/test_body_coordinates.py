import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch

from pygeoid.models import GlobalGravityModel
from pygeoid.models._body_coordinates import _body_coordinates


def test_body():
    m = GlobalGravityModel(
        name="X",
        body="Synthetic",
        frame="F",
        tide_system=None,
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics([1], [0]),
    )
    kw = dict(
        ids=["a"],
        latitude=[0] * u.deg,
        longitude=[-30] * u.deg,
        vertical=[1] * u.m,
        latitude_kind="geodetic",
        longitude_direction="west",
        ellipsoid=Ellipsoid("S", "Synthetic", 2 * u.m, 0.1),
        frame="F",
        epoch=Epoch(2451545, scale="tt"),
        spin=-0.1 * u.rad / u.s,
    )
    ids, p, spin, mag = _body_coordinates(m, **kw)
    assert spin.magnitude == -0.1 and mag.magnitude == 0.1
    np.testing.assert_allclose(
        p[0].xyz.nominal.magnitude, [3 * np.sqrt(3) / 2, 1.5, 0], atol=1e-15
    )
    with pytest.raises(ValueError):
        _body_coordinates(m, **(kw | {"frame": None}))
    kw["longitude"] = u.Quantity(np.array([30], dtype=np.uint8), u.deg)
    west = _body_coordinates(m, **kw)[1][0]
    np.testing.assert_allclose(
        west.xyz.nominal.magnitude, [3 * np.sqrt(3) / 2, -1.5, 0], atol=1e-15
    )
