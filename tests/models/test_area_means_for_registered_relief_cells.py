from math import cos, pi

import numpy as np
import pytest
from scipy.integrate import dblquad
from thegeodesy import u
from thegeodesy.referencing.heights import VerticalReference

from pygeoid.models._relief_cell_mean import _relief_cell_mean
from pygeoid.models._topographic_samples import _topographic_samples

REFERENCE = VerticalReference("orthometric", "Synthetic G", "zero-tide")
RADIUS = 6371 * u.km


def evaluate(y, x, z, ty, tx, **changes):
    options = (
        dict(
            registration="node",
            periodic=False,
            missing=np.zeros(np.shape(z), bool),
            vertical_reference=REFERENCE,
            radius=RADIUS,
        )
        | changes
    )
    return _relief_cell_mean(
        y * u.deg, x * u.deg, z * u.m, ty * u.deg, tx * u.deg, **options
    )


def integrate(surface, south, north, west, east):
    # Independent numerical integration in radians, with latitude as outer
    # variable; surface is supplied in degrees and heights in metres.
    y0, y1, x0, x1 = np.deg2rad([south, north, west, east])

    def weight(lon, lat):
        return cos(lat)

    def integrand(lon, lat):
        return surface(lat * 180 / pi, lon * 180 / pi) * cos(lat)

    area, _ = dblquad(weight, y0, y1, x0, x1, epsabs=1e-14, epsrel=1e-13)
    value, _ = dblquad(integrand, y0, y1, x0, x1, epsabs=1e-13, epsrel=1e-13)
    return value / area, area * RADIUS.m_as(u.m) ** 2


def test_bilinear_clipped_cell_and_centre_difference():
    y, x = [20, 60], [10, 30]

    def surface(lat, lon):
        a, b = (lat - 20) / 40, (lon - 10) / 20
        return 2 + 3 * a - 4 * b + 5 * a * b

    z = [[surface(i, j) for j in x] for i in y]
    ty, tx = [[30, 55]], [[12, 26]]
    result = evaluate(y, x, z, ty, tx)
    want, area = integrate(surface, *ty[0], *tx[0])
    # Height tolerance covers tens of binary64 roundoff units for O(1 m)
    # values. Relative area tolerance 2e-13 covers quadrature and binary64.
    np.testing.assert_allclose(result.heights.m_as(u.m), [want], rtol=0, atol=3e-14)
    np.testing.assert_allclose(result.area.m_as(u.m**2), [area], rtol=2e-13)
    assert result.coverage.tolist() == [1.0]
    assert result.reference is REFERENCE
    assert not result.missing.any()
    centre, invalid = _topographic_samples(
        y * u.deg,
        x * u.deg,
        z * u.m,
        42.5 * u.deg,
        19 * u.deg,
        registration="node",
        periodic=False,
        missing=np.zeros((2, 2), bool),
    )
    assert not invalid
    assert abs(result.heights[0] - centre).m_as(u.m) > 0.05
    reverse = evaluate(y[::-1], x[::-1], np.asarray(z)[::-1, ::-1], ty, tx)
    np.testing.assert_array_equal(reverse.heights.m_as(u.m), result.heights.m_as(u.m))


def test_wrapped_polar_cap():
    y, x = [60, 90], [0, 180, 360]
    z = [[1, 7, 1], [10, 10, 10]]

    def surface(lat, lon):
        t = (lat - 60) / 30
        wrapped = lon % 360
        return (1 - t) * (1 + 6 * min(wrapped, 360 - wrapped) / 180) + 10 * t

    result = evaluate(y, x, z, [[70, 90]], [[350, 370]], periodic=True)
    # Split numerical integration at the physical seam independently.
    a, aa = integrate(surface, 70, 90, 350, 360)
    b, ab = integrate(surface, 70, 90, 360, 370)
    want = (a * aa + b * ab) / (aa + ab)
    np.testing.assert_allclose(result.heights.m_as(u.m), [want], rtol=0, atol=3e-14)
    np.testing.assert_allclose(result.area.m_as(u.m**2), [aa + ab], rtol=2e-13)
    assert result.coverage.tolist() == [1.0]
    centre = surface(80, 360)
    assert abs(result.heights.m_as(u.m)[0] - centre) > 0.5
    # Tiny cap: ordinary sin(north)-sin(south) rounds to zero.
    tiny = evaluate(
        [89.999999, 90],
        [0, 360],
        [[7]],
        [[89.999999, 90]],
        [[-180, 180]],
        registration="pixel",
        periodic=True,
    )
    cap = 4 * pi * RADIUS.m_as(u.m) ** 2 * np.sin(np.deg2rad(90 - 89.999999) / 2) ** 2
    np.testing.assert_allclose(tiny.area.m_as(u.m**2), [cap], rtol=3e-15)
    assert tiny.heights.m_as(u.m).tolist() == [7.0]


def test_constant_cells_and_partial_coverage():
    result = evaluate(
        [0, 30, 60],
        [0, 10],
        [[0], [8]],
        [[0, 60], [0, 60], [60, 80]],
        [[0, 10], [0, 20], [0, 10]],
        registration="pixel",
        minimum_coverage=0.5,
    )
    a = integrate(lambda *_: 0, 0, 30, 0, 10)[1]
    b = integrate(lambda *_: 0, 30, 60, 0, 10)[1]
    np.testing.assert_allclose(
        result.heights.m_as(u.m)[:2], [8 * b / (a + b)] * 2, atol=2e-14, rtol=0
    )
    np.testing.assert_allclose(result.coverage, [1, 0.5, 0], atol=2e-15, rtol=0)
    assert result.missing.tolist() == [False, False, True]
    assert np.isnan(result.heights.m_as(u.m)[2])
    kw = dict(registration="pixel", missing=[[False], [True]])
    masked = evaluate([0, 30, 60], [0, 10], [[0], [np.nan]], [[0, 60]], [[0, 10]], **kw)
    assert masked.missing.tolist() == [True]
    np.testing.assert_allclose(masked.coverage, [a / (a + b)], atol=2e-15, rtol=0)
    available = evaluate(
        [0, 30, 60],
        [0, 10],
        [[0], [np.nan]],
        [[0, 60]],
        [[0, 10]],
        minimum_coverage=0.5,
        **kw,
    )
    assert available.heights.m_as(u.m).tolist() == [0.0]
    assert available.reference == REFERENCE


def test_missing_node_excludes_positive_area_not_neighbour_touch():
    y, x = [0, 10, 20], [0, 10]
    z = [[2, 2], [2, 2], [np.nan, 3]]
    mask = [[False, False], [False, False], [True, False]]
    result = evaluate(
        y,
        x,
        z,
        [[0, 10], [0, 20]],
        [[0, 10], [0, 10]],
        missing=mask,
        minimum_coverage=0.0,
    )
    np.testing.assert_array_equal(result.heights.m_as(u.m), [2, 2])
    assert result.coverage[0] == 1
    expected = np.sin(np.deg2rad(10)) / np.sin(np.deg2rad(20))
    np.testing.assert_allclose(result.coverage[1], expected, atol=2e-15, rtol=0)


@pytest.mark.parametrize(
    "changes",
    [
        {"registration": "centre"},
        {"periodic": True},
        {"vertical_reference": None},
        {"radius": 0 * u.m},
        {"minimum_coverage": 1.1},
        {"missing": [[0, 0], [0, 0]]},
    ],
)
def test_invalid_policy(changes):
    with pytest.raises(ValueError):
        evaluate([0, 10], [0, 10], [[1, 1], [1, 1]], [[0, 10]], [[0, 10]], **changes)


def test_invalid_geometry_pole_and_seam():
    for y, x, z, ty, tx, kw in (
        ([10, 0, 10], [0, 10], [[1, 1]] * 3, [[0, 10]], [[0, 10]], {}),
        (
            [0, 90],
            [0, 180, 360],
            [[1, 2, 1], [1, 2, 1]],
            [[0, 10]],
            [[0, 10]],
            {"periodic": True},
        ),
        (
            [0, 10],
            [0, 180, 360],
            [[1, 2, 3], [1, 2, 1]],
            [[0, 10]],
            [[0, 10]],
            {"periodic": True},
        ),
        ([0, 10], [0, 10], [[1, 1], [1, 1]], [[10, 0]], [[0, 10]], {}),
        ([0, 10], [0, 10], [[1, 1], [1, 1]], [[0, 10]], [[0, 361]], {}),
    ):
        with pytest.raises(ValueError):
            evaluate(y, x, z, ty, tx, **kw)
