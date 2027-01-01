import numpy as np
import pytest
from thegeodesy import u

from pygeoid.estimation._raster_modes import _raster_modes
from pygeoid.models._topographic_samples import _topographic_samples


def test_shared_bias_corner_axis_and_masked_noncontributors():
    y = np.array([0, 2, 4]) * u.deg
    x = np.array([10, 12, 14]) * u.deg
    z = np.array([[1, 2, 3], [4, np.nan, 6], [7, 8, 9.0]])
    missing = np.isnan(z)
    # Corner, horizontal and vertical single-axis weights: none of these
    # uses the masked centre. Next two are missing and last is outside.
    py = np.array([0, 0, 1, 1, 2, 5, 4]) * u.deg
    px = np.array([10, 11, 10, 11, 12, 11, 14]) * u.deg
    b = np.full(z.shape, 2.0)
    b[missing] = np.nan
    field = np.array([[3, -1, 2], [7, np.inf, 4], [-2, 1, 6.0]])
    out = _raster_modes(
        y,
        x,
        z * u.m,
        py,
        px,
        registration="node",
        periodic=False,
        missing=missing,
        modes={"shared": b * u.m, "local": field * u.m},
    )
    np.testing.assert_array_equal(
        out.missing, [False, False, False, True, True, True, False]
    )
    np.testing.assert_array_equal(
        out.nominal.m_as(u.m), [1, 1.5, 2.5, np.nan, np.nan, np.nan, 9]
    )
    assert tuple(out.responses) == ("shared", "local")
    np.testing.assert_array_equal(
        out.responses["shared"].m_as(u.m), [2, 2, 2, np.nan, np.nan, np.nan, 2]
    )
    np.testing.assert_array_equal(
        out.responses["local"].m_as(u.m), [3, 1, 5, np.nan, np.nan, np.nan, 6]
    )
    # Shared amplitude cancels in a pair difference. It must not become
    # two independent marginal node errors or be divided by sqrt(2).
    response = out.responses["shared"].m_as(u.m)
    assert response[0] - response[2] == 0
    assert response[0] + response[2] == 4


def test_independent_bilinear_polynomial_and_finite_perturbation():
    y = np.array([20, 24]) * u.deg
    x = np.array([10, 12]) * u.deg
    # Scalar mode f(u,v)=2+3u-4v+5uv, u longitude frac, v latitude frac.
    mode = np.array([[2, 5], [-2, 6.0]])
    z = np.array([[10, 12], [16, 18.0]])
    py = np.array([[23, 20], [24, 22]]) * u.deg
    px = np.array([[10.5, 11], [12, 11]]) * u.deg
    kw = dict(registration="node", periodic=False, missing=np.zeros((2, 2), bool))
    result = _raster_modes(y, x, z * u.m, py, px, **kw, modes={"one": mode * u.m})
    ufrac = (px.magnitude - 10) / 2
    vfrac = (py.magnitude - 20) / 4
    independent = 2 + 3 * ufrac - 4 * vfrac + 5 * ufrac * vfrac
    np.testing.assert_array_equal(result.responses["one"].m_as(u.m), independent)
    # Use two-sided perturbations of the independently declared raster.
    # Dyadic step and coordinates make both values exact binary64 here.
    step = 2.0**-8
    a, am = _topographic_samples(y, x, (z + step * mode) * u.m, py, px, **kw)
    b, bm = _topographic_samples(y, x, (z - step * mode) * u.m, py, px, **kw)
    np.testing.assert_array_equal(am, result.missing)
    np.testing.assert_array_equal(bm, result.missing)
    np.testing.assert_array_equal(((a - b) / (2 * step)).m_as(u.m), independent)
    # Compatible length units convert once, and axes can both descend.
    other = _raster_modes(
        y[::-1],
        x[::-1],
        z[::-1, ::-1] * u.m,
        py,
        px,
        **(kw | {"missing": kw["missing"][::-1, ::-1]}),
        modes={"one": 100 * mode[::-1, ::-1] * u.cm},
    )
    np.testing.assert_array_equal(other.nominal.m_as(u.m), result.nominal.m_as(u.m))
    np.testing.assert_array_equal(other.responses["one"].m_as(u.m), independent)


def test_periodic_seam_and_pole_consistency():
    y = np.array([-10, 90]) * u.deg
    x = np.array([0, 120, 240, 360]) * u.deg
    z = np.array([[1, 2, 3, 1], [10, 10, 10, 10.0]])
    d = np.array([[2, -4, 8, 2], [5, 5, 5, 5.0]])
    py = np.array([-10, -10, -10, -10, 90, 90]) * u.deg
    px = np.array([-1, 359, 360, 0, -200, 721]) * u.deg
    kw = dict(registration="node", periodic=True, missing=np.zeros(z.shape, bool))
    out = _raster_modes(y, x, z * u.m, py, px, **kw, modes={"seamed": d * u.m})
    expected = np.array([2 + (8 - 2) / 120, 2 + (8 - 2) / 120, 2, 2, 5, 5])
    np.testing.assert_allclose(
        out.responses["seamed"].m_as(u.m), expected, atol=2e-15, rtol=0
    )
    assert not out.missing.any()
    rev = _raster_modes(
        y[::-1],
        x[::-1],
        z[::-1, ::-1] * u.m,
        py,
        px,
        **kw,
        modes={"seamed": d[::-1, ::-1] * u.m},
    )
    np.testing.assert_array_equal(
        rev.responses["seamed"].m_as(u.m), out.responses["seamed"].m_as(u.m)
    )
    for wrong, reason in (
        (np.array([[2, -4, 8, 3], [5, 5, 5, 5]]), "seam"),
        (np.array([[2, -4, 8, 2], [5, 6, 5, 5]]), "pole"),
    ):
        with pytest.raises(ValueError, match=reason):
            _raster_modes(y, x, z * u.m, py, px, **kw, modes={"bad": wrong * u.m})


def test_cell_centres_no_extrapolation_or_area_inference():
    y = x = np.array([0.5, 1.5]) * u.deg
    z = np.array([[1, 2], [3, 4]])
    mode = np.array([[2, -2], [6, 2]])
    py = np.array([1, 0.5, 0, 2]) * u.deg
    px = np.array([1, 1.5, 1, 1]) * u.deg
    kw = dict(registration="cell", periodic=False, missing=np.zeros((2, 2), bool))
    result = _raster_modes(y, x, z * u.m, py, px, **kw, modes={"cell": mode * u.m})
    np.testing.assert_array_equal(
        result.responses["cell"].m_as(u.m), [2, -2, np.nan, np.nan]
    )
    np.testing.assert_array_equal(result.missing, [False, False, True, True])
    with pytest.raises(ValueError, match="registration"):
        _raster_modes(
            y,
            x,
            z * u.m,
            py,
            px,
            **(kw | {"periodic": True}),
            modes={"cell": mode * u.m},
        )


@pytest.mark.parametrize(
    "change",
    [
        {"registration": "edge"},
        {"periodic": 1},
        {"modes": {}},
        {"modes": {" ": np.ones((2, 2)) * u.m}},
        {"modes": {"bad": np.ones((2, 3)) * u.m}},
        {"modes": {"bad": np.array([[1, 2], [3, np.nan]]) * u.m}},
        {"modes": {"bad": np.ones((2, 2)) * u.s}},
        {"modes": {"bad": np.ma.array(np.ones((2, 2)), mask=[[0, 0], [0, 1]]) * u.m}},
        {"missing": np.zeros((2, 2), dtype=int)},
    ],
)
def test_invalid_modes_and_support(change):
    y = x = np.array([0, 1]) * u.deg
    z = np.ones((2, 2)) * u.m
    kw = dict(
        registration="node",
        periodic=False,
        missing=np.zeros((2, 2), bool),
        modes={"one": z},
    )
    with pytest.raises((ValueError, TypeError)):
        _raster_modes(y, x, z, [0] * u.deg, [0] * u.deg, **(kw | change))
