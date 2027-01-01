import numpy as np
from thegeodesy import u

from pygeoid.io._topography_grid import _topography_grid


def test_signed_offshore():
    d = 1 / 60
    block = dict(
        latitude=[d / 2, 2 * d] * u.deg,
        unwrapped=[180 + d / 2, 180] * u.deg,
        missing=np.array([False, False]),
        height=[8, 9] * u.m,
    )
    args = (
        [d, 0, 180, 180 + d] * u.deg,
        [-d, d] * u.deg,
        [[-2, -4], [0, -2]] * u.m,
        [block],
    )
    kw = dict(
        registration="gridline",
        vertical_reference="geoid",
        seam="none",
        source_identity="synthetic",
    )
    src, original, v, mask = next(
        _topography_grid(*args, missing=np.zeros((2, 2), bool), **kw)
    )
    assert src == "synthetic" and original is block
    np.testing.assert_allclose(v.magnitude[0], -2, atol=1e-12)
    assert mask.tolist() == [False, True]
    assert next(_topography_grid(*args, missing=[[False, True], [False, False]], **kw))[
        3
    ].all()


def test_mask_cannot_broadcast_across_samples():
    import pytest

    d = 1 / 60
    block = dict(latitude=[0, d] * u.deg, unwrapped=[0, d] * u.deg, missing=[False])
    with pytest.raises(ValueError):
        next(
            _topography_grid(
                [0, d, 0, d] * u.deg,
                [d, d] * u.deg,
                [[1, 2], [3, 4]] * u.m,
                [block],
                registration="gridline",
                vertical_reference="geoid",
                seam="none",
                missing=np.zeros((2, 2), bool),
                source_identity="local",
            )
        )
