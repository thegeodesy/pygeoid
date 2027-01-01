import numpy as np
import pytest
from thegeodesy import u

from pygeoid.models._geoid_height import _geoid_height


def test_height():
    p = u.m**2 / u.s**2
    gamma = 9.81
    R = 6371000.0
    re = 6378137.0
    GM = 3.986004418e14
    A = -2e-7 * GM
    B = GM * R**2 * 1e-7 * (-np.sqrt(5) / 2)
    t = A / re + B / re**3
    z = t / gamma
    ts = A / (re + z) + B / (re + z) ** 3
    G = 6.6743e-11
    rho = 2670
    H = 1200.0
    args = (
        t * p,
        ts * p,
        gamma * u.m / u.s**2,
        H * u.m,
        rho * u.kg / u.m**3,
        G * u.m**3 / u.kg / u.s**2,
    )
    out = _geoid_height(*args)
    np.testing.assert_allclose(
        [q.magnitude for q in out],
        [z, 0.16435780707162168, -2.149114700636933, -2.149115760540369],
        rtol=2e-15,
    )
    assert _geoid_height(*args[:3], 0 * u.m, *args[4:])[1].magnitude == 0
    with pytest.raises(ValueError):
        _geoid_height(*args[:2], 0 * u.m / u.s**2, *args[3:])

    extreme = _geoid_height(
        *args[:3], 1e160 * u.m, 1e-160 * rho * args[4].units, 1e-160 * G * args[5].units
    )
    assert extreme[1].magnitude == pytest.approx(
        2 * np.pi * G * rho / gamma, rel=2e-15, abs=0
    )
