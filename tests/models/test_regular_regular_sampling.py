import numpy as np
import pytest
from thegeodesy import gravity, u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch

from pygeoid.models import GravityModel
from pygeoid.models._regular_sampling import _regular_sampling


def test_regular():
    m = GravityModel(
        name="X",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics([1], [0]),
    )
    kw = dict(
        ellipsoid=Ellipsoid("S", "Earth", 2 * u.m, 0),
        frame="F",
        epoch=Epoch(2451545, scale="tt"),
        tide_system="zero-tide",
        mask=[[False, False]],
        block_size=2,
    )
    args = (m, [30] * u.deg, [20, 200] * u.deg, 0 * u.m)
    _, ids, paired, _ = next(_regular_sampling(*args, opt_in=False, **kw))
    tag, ids, ring, _ = next(_regular_sampling(*args, opt_in=True, **kw))
    if hasattr(gravity, "evaluate_harmonic_rings"):
        assert tag == "ring"
        np.testing.assert_allclose(
            ring.field.potential.magnitude.ravel(),
            paired.field.samples.rows.values.nominal.magnitude,
            atol=1e-14,
        )
    else:
        assert tag == "paired"

    with pytest.raises(ValueError):
        list(_regular_sampling(*args, opt_in=True, **(kw | dict(block_size=0))))
    assert (
        next(_regular_sampling(*args, opt_in=True, **(kw | dict(block_size=1))))[0]
        == "paired"
    )
    with pytest.raises((TypeError, ValueError)):
        list(_regular_sampling(*args, opt_in=True, **(kw | dict(epoch="unknown"))))
