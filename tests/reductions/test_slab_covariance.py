import numpy as np
from thegeodesy import u

from pygeoid.estimation._slab_responses import _slab_responses
from pygeoid.reductions._topographic_slab import _topographic_slab


def test_joint():
    G = 6.6743e-11
    unit = u.m / u.s**2
    rho = u.kg / u.m**3
    gu = u.m**3 / u.kg / u.s**2
    h = np.array([10.0, -20.0, 0.0, 0.0])
    a = np.array([1.0, 2.0, 3.0, 4.0])
    mask = [False, False, False, True]
    kw = dict(
        land_density=2670 * rho,
        submerged_density=1645 * rho,
        gravitational_constant=G * gu,
        mask=mask,
    )
    nominal, _ = _topographic_slab(a * unit, h * u.m, restore=False, **kw)
    restored, _ = _topographic_slab(nominal, h * u.m, restore=True, **kw)
    np.testing.assert_allclose(
        restored.nominal.magnitude[:3], a[:3], rtol=0, atol=1e-15
    )
    dh = np.array([1.0, 2.0, 0.0, 0.0])
    dr = np.array([2.0, -3.0, 0.0, 0.0])
    da = np.array([0.1, -0.2, 0.0, 0.0])
    existing = da - 2 * np.pi * G * np.array([2670, 1645, 2670, 0]) * dh
    result = _slab_responses(
        h * u.m,
        gravitational_constant=G * gu,
        density_responses={"joint": dr * rho},
        existing={"joint": existing * unit},
        missing=mask,
        restore=False,
    )

    def evaluate(e):
        out, _ = _topographic_slab(
            (a + e * da) * unit,
            (h + e * dh) * u.m,
            restore=False,
            **(
                kw
                | {
                    "land_density": (2670 + 2 * e) * rho,
                    "submerged_density": (1645 - 3 * e) * rho,
                }
            ),
        )
        return out.nominal.magnitude[:3]

    fd = (evaluate(0.001) - evaluate(-0.001)) / 0.002
    np.testing.assert_allclose(result["joint"].magnitude[:3], fd, rtol=0, atol=3e-13)
    J = result["joint"].magnitude[:3]
    np.testing.assert_allclose(np.outer(J, J), np.outer(fd, fd), rtol=0, atol=1e-13)

    back = _slab_responses(
        h * u.m,
        gravitational_constant=G * gu,
        density_responses={"joint": dr * rho},
        existing=result,
        missing=mask,
        restore=True,
    )
    np.testing.assert_allclose(back["joint"].magnitude, existing, rtol=2e-15, atol=0)
    assert result["joint"].magnitude[3] == 0
