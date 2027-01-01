import numpy as np
import pytest
from thegeodesy import u

from pygeoid.estimation._terrain_modes import _terrain_modes


def test_shared():
    ids = ("a", "b")
    G = 1 * u.m**3 / u.kg / u.s**2
    rho = np.array([2, -2]) * u.kg / u.m**3
    kw = dict(
        density_contrast=rho,
        gravitational_constant=G,
        height_modes={"s": (ids, [1, 1] * u.m)},
        density_modes={"s": (ids, [-2, 2] * u.kg / u.m**3)},
        covariance=[[1]],
        source_ids=["s"],
        missing=[False, False],
        restore=False,
    )
    _, _, r, var = _terrain_modes(ids, [1, 1] * u.m, **kw)
    np.testing.assert_array_equal(r["s"].magnitude, [0, 0])
    np.testing.assert_array_equal(var.magnitude, [0, 0])
    with pytest.raises(ValueError):
        _terrain_modes(
            ids,
            [1, 1] * u.m,
            **(kw | dict(height_modes={"s": (ids[::-1], [1, 1] * u.m)})),
        )


def test_correlated_modes():
    ids = ("p",)
    density = u.kg / u.m**3
    kw = dict(
        density_contrast=2 * density,
        gravitational_constant=1 * u.m**3 / u.kg / u.s**2,
        height_modes={"h": (ids, [1] * u.m)},
        density_modes={"d": (ids, [-2] * density)},
        source_ids=["h", "d"],
        missing=[False],
        restore=True,
    )

    def variance(c):
        return _terrain_modes(ids, [1] * u.m, covariance=c, **kw)[-1].magnitude

    np.testing.assert_allclose(variance([[1, 0.5], [0.5, 1]]), [16 * np.pi**2])
    np.testing.assert_allclose(variance([[1, 1], [1, 1]]), 0, atol=1e-25)
    for c in (
        np.ma.array(np.eye(2), mask=True),
        np.eye(2, dtype=complex),
        np.diag([1e-20, -1e-20]),
        np.eye(2, dtype=bool),
    ):
        with pytest.raises(ValueError):
            variance(c)
    with pytest.raises(ValueError):
        _terrain_modes(
            ["p", "q"],
            [1] * u.m,
            covariance=np.eye(2),
            **(kw | dict(height_modes={}, density_modes={}, source_ids=[])),
        )
