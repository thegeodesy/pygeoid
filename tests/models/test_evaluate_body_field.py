import numpy as np
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch

from pygeoid.models import GravityModel
from pygeoid.models._body_field import _body_field


def test_body():
    m = GravityModel(
        name="M",
        body="Synthetic",
        frame="F",
        tide_system=None,
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics([1, 0, 0], [0, 0, 1]),
    )
    sites, spin, mag, result = _body_field(
        m,
        block_size=1,
        ids=["a"],
        latitude=[0] * u.deg,
        longitude=[30] * u.deg,
        vertical=[3] * u.m,
        latitude_kind="planetocentric",
        longitude_direction="west",
        ellipsoid=Ellipsoid("S", "Synthetic", 2 * u.m, 0.1),
        frame="F",
        epoch=Epoch(2451545, scale="tt"),
        spin=-0.1 * u.rad / u.s,
    )
    assert sites.ids == ("a",)
    np.testing.assert_allclose(
        result.field.samples.rows.values.nominal.magnitude,
        [4 / 3 * (1 - 2 / 3 * np.sqrt(3) / 2)],
        atol=1e-14,
    )
