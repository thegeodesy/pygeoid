import numpy as np
from thegeodesy import u

from pygeoid.io._topography_nodes import _registered_samples


def test_samples():
    d = 1 / 60
    block = dict(
        latitude=[d / 2, 2 * d] * u.deg,
        unwrapped=[d / 2, 0] * u.deg,
        missing=np.array([False, False]),
        height=[8, 9] * u.m,
    )
    args = ([d, 0, 0, d] * u.deg, [-d, d] * u.deg, [[2, 4], [0, 2]] * u.m, [block])
    out = next(
        _registered_samples(
            *args,
            registration="gridline",
            vertical_reference="geoid",
            seam="none",
            missing=np.zeros((2, 2), bool),
        )
    )
    assert out[0] is block and out[1][0].magnitude == 2 and out[2][1]
    out = next(
        _registered_samples(
            *args,
            registration="gridline",
            vertical_reference="geoid",
            seam="none",
            missing=[[False, True], [False, False]],
        )
    )
    assert out[2].all()
