import numpy as np
from thegeodesy import u

from pygeoid.models._monthly_points import _monthly_points


def test_moving_hole():
    a = np.array([[0, 2], [4, 6]]) * u.m
    rows = [
        ("Jan", a, [[False] * 2] * 2),
        ("Feb", None, None),
        ("Mar", a, [[False, True], [False, False]]),
    ]
    r = list(
        _monthly_points(
            rows,
            latitudes=[0, 1] * u.deg,
            longitudes=[0, 1] * u.deg,
            latitude=[0.5, 0] * u.deg,
            longitude=[0.5, 0] * u.deg,
            ids=("X", "Y"),
            registration="node",
            periodic=False,
            unit=u.cm,
        )
    )
    assert r[0][2].magnitude.tolist() == [300, 0]
    assert r[1][2] is None and r[2][3].tolist() == [True, False]


def test_blank_site_label():
    import pytest

    with pytest.raises(ValueError):
        list(
            _monthly_points(
                [("Jan", None, None)],
                latitudes=[0, 1] * u.deg,
                longitudes=[1, 2] * u.deg,
                latitude=[0] * u.deg,
                longitude=[0] * u.deg,
                ids=[""],
                registration="node",
                periodic=False,
                unit=u.m,
            )
        )
