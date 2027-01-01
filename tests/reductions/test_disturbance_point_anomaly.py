import numpy as np
import pytest
from thegeodesy import u

from pygeoid.reductions._point_anomaly import _point_anomaly


def test_two_heights():
    ids = ("P",)
    unit = u.m / u.s**2
    a = (ids, [[3, 0, 4]] * unit)
    p = (ids, [[0, 0, 4]] * unit)
    q = (ids, [[0, 0, 6]] * unit)
    _, d, v, dp, vp = _point_anomaly(a, p, q, ids=ids)
    assert (d.magnitude[0], v.magnitude[0], dp.magnitude[0], vp.magnitude[0]) == (
        1,
        -1,
        0,
        -2,
    )
    assert (
        _point_anomaly(a, p, p, ids=ids)[1].magnitude[0]
        == _point_anomaly(a, p, p, ids=ids)[2].magnitude[0]
    )
    with pytest.raises(ValueError):
        _point_anomaly(a, p, (("Q",), q[1]), ids=ids)


def test_unsigned_perturbation():

    ids = ("S",)
    unit = u.m / u.s**2
    a = (ids, u.Quantity(np.array([[0, 0, 3]], dtype=np.uint8), unit))
    p = (ids, u.Quantity(np.array([[0, 0, 5]], dtype=np.uint8), unit))
    assert _point_anomaly(a, p, p, ids=ids)[3].magnitude[0] == -2
