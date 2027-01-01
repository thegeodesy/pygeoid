import numpy as np
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch

from pygeoid.models import GlobalGravityModel
from pygeoid.models._rectangular_field import _rectangular_field


def test_rect():
    m = GlobalGravityModel(
        name="X",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics([1], [0]),
    )
    blocks = list(
        _rectangular_field(
            m,
            [90, 0] * u.deg,
            [0, 180, 360] * u.deg,
            [[0, 0, 0], [1, 2, 1]] * u.m,
            ellipsoid=Ellipsoid("S", "Earth", 2 * u.m, 0),
            frame="F",
            epoch=Epoch(2451545, scale="tt"),
            tide_system="zero-tide",
            mask=[[False, True, False], [False] * 3],
            block_size=4,
        )
    )
    np.testing.assert_array_equal(np.concatenate([b[0] for b in blocks]), np.arange(6))
    np.testing.assert_allclose(
        np.concatenate(
            [b[1].field.samples.rows.values.nominal.magnitude for b in blocks]
        ),
        [2, 2, 2, 4 / 3, 1, 4 / 3],
        rtol=1e-14,
    )

    kw = dict(
        ellipsoid=Ellipsoid("S", "Earth", 2 * u.m, 0),
        frame="F",
        epoch=Epoch(2451545, scale="tt"),
        tide_system="zero-tide",
        mask=[[False]],
        block_size=1,
    )
    with np.testing.assert_raises(ValueError):
        list(
            _rectangular_field(
                m,
                [0] * u.deg,
                [0] * u.deg,
                u.Quantity(np.ma.array([[0]], mask=True), u.m),
                **kw,
            )
        )
    with np.testing.assert_raises(ValueError):
        list(
            _rectangular_field(
                m,
                [0] * u.deg,
                [0] * u.deg,
                0 * u.m,
                **(kw | dict(mask=np.ma.array([[False]], mask=True))),
            )
        )
