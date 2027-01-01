import numpy as np
import pytest
from thegeodesy import u

from pygeoid.estimation._terrain_modes import _terrain_modes


def test_selected_covariance():
    ids = ("a", "b", "gap")
    h = np.array([1.0, -2.0, 3.0])
    den = u.kg / u.m**3
    G = 1 * u.m**3 / u.kg / u.s**2
    pairs = [("a", "b"), ("b", "a"), ("a", "a"), ("gap", "a")]
    kw = dict(
        gravitational_constant=G,
        density_contrast=2 * den,
        height_modes={"height": (ids, [1, 3, 0] * u.m)},
        density_modes={"density": (ids, [2, 2, 2] * den)},
        source_ids=("density", "height"),
        missing=[False, False, True],
        pairs=pairs,
    )
    # Independent analytic rows in declared order: 2π G [h δρ, ρ δh].
    r = 2 * np.pi * np.array([[2, 2], [-4, 6]])
    for c in (
        np.array([[1.0, 0.5], [0.5, 1]]),
        np.array([[1.0, -1], [-1, 1]]),
        np.ones((2, 2)),
    ):
        a = _terrain_modes(ids, h * u.m, covariance=c, restore=False, **kw)
        b = _terrain_modes(ids, h * u.m, covariance=c, restore=True, **kw)
        reference = r @ c @ r.T
        for result in (a, b):
            assert result[1] == ("density", "height")
            labels, values = result[-1]
            assert labels == tuple(pairs)
            expected = [reference[0, 1], reference[1, 0], reference[0, 0], np.nan]
            np.testing.assert_allclose(
                values.m_as(u.m**2 / u.s**4), expected, rtol=2e-14, atol=2e-13
            )
        for key in a[1]:
            np.testing.assert_array_equal((a[2][key] + b[2][key]).magnitude, 0)
    with pytest.raises(ValueError):
        _terrain_modes(ids, h * u.m, covariance=[[1, 0], [0, -1]], restore=True, **kw)
    with pytest.raises(ValueError):
        _terrain_modes(
            ids,
            h * u.m,
            covariance=np.eye(2),
            restore=True,
            **(kw | {"pairs": [("a", "unknown")]}),
        )
    with pytest.raises(ValueError):
        _terrain_modes(
            ids,
            h * u.m,
            covariance=np.eye(2),
            restore=True,
            **(kw | {"density_contrast": np.nan * den}),
        )
