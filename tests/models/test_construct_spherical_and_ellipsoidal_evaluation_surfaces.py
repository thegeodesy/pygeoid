"""Independent oblate Cartesian coordinates and normal/sphere controls."""

from math import cos, pi, sin, sqrt

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.metrology import Quantity
from thegeodesy.referencing import Epoch
from thegeodesy.referencing.heights import Height, VerticalReference

from pygeoid.models._evaluation_surface import _evaluation_surface
from pygeoid.models._topographic_samples import _resolve_computation_heights

ELL = Ellipsoid("oblate", "Earth", 10 * u.m, 0.2)
REF = VerticalReference("ellipsoidal", "F oblate", "zero-tide")
EPOCH = Epoch(2451545, scale="tt")
LAT = np.array([90.0, 45.0, 0.0, -90.0])
LON = np.array([30.0, 120.0, 390.0])
IDS = tuple(f"{i}/{j}" for i in range(len(LAT)) for j in range(len(LON)))
KW = dict(
    ids=IDS,
    ellipsoid=ELL,
    reference=REF,
    frame="F",
    epoch=EPOCH,
    mask=np.zeros((4, 3), bool),
)


def independent(phi, lam, h, radius=None):
    # Geodetic normal n and Cartesian ellipsoid coordinates:
    # X=(N+h)cos(phi)cos(lam), Y=(N+h)cos(phi)sin(lam),
    # Z=(N(1-e²)+h)sin(phi), N=a/sqrt(1-e² sin²(phi)).
    a, e2 = 10.0, 0.2 * (2 - 0.2)
    prime = a / sqrt(1 - e2 * sin(phi) ** 2)
    up = np.array([cos(phi) * cos(lam), cos(phi) * sin(lam), sin(phi)])
    north = np.array([-sin(phi) * cos(lam), -sin(phi) * sin(lam), cos(phi)])
    east = np.array([-sin(lam), cos(lam), 0])
    p = np.array([prime * up[0], prime * up[1], prime * (1 - e2) * up[2]])
    if radius is not None:
        # Independent quadratic root for intersection with fixed radius.
        dot = p @ up
        h = -dot + sqrt(dot * dot + radius * radius - p @ p)
    xyz = p + h * up
    return h, xyz, np.stack((north, east, -up))


@pytest.mark.parametrize("sphere", [False, True])
def test_declared_surfaces(sphere):
    selection = (
        dict(surface="sphere", radius=12 * u.m)
        if sphere
        else dict(surface="ellipsoid", height=Height(2 * u.m, REF))
    )
    result = _evaluation_surface(LAT * u.deg, LON * u.deg, **KW, **selection)
    assert result.ids == IDS and result.shape == (4, 3)
    assert (
        result.sites.ids == IDS
        and result.sites.body == "Earth"
        and result.sites.frame == "F"
    )
    assert result.sites.epochs == (EPOCH,) * len(IDS)
    np.testing.assert_allclose(result.latitude.m_as(u.deg), LAT, atol=1e-13, rtol=0)
    np.testing.assert_allclose(result.longitude.m_as(u.deg), LON, atol=1e-13, rtol=0)
    expected = [
        independent(phi, lam, 2.0, 12.0 if sphere else None)
        for phi in np.deg2rad(LAT)
        for lam in np.deg2rad(LON)
    ]
    h = np.array([v[0] for v in expected])
    xyz = np.stack([v[1] for v in expected])
    axes = np.stack([v[2] for v in expected])
    # Allow coordinate conversion and inverse to round off at 10 m scale.
    np.testing.assert_allclose(
        result.effective_height.values.nominal.m_as(u.m), h, atol=3e-14, rtol=0
    )
    actual = result.sites.xyz.nominal.m_as(u.m).reshape(-1, 3)
    np.testing.assert_allclose(actual, xyz, atol=3e-14, rtol=0)
    np.testing.assert_allclose(
        [f.matrix for f in result.local_frames], axes, atol=3e-14, rtol=0
    )
    rad = np.linalg.norm(xyz, axis=1)
    psi = np.arctan2(xyz[:, 2], np.hypot(xyz[:, 0], xyz[:, 1]))
    np.testing.assert_allclose(
        result.geocentric_radius.values.nominal.m_as(u.m), rad, atol=3e-14, rtol=0
    )
    np.testing.assert_allclose(
        result.geocentric_latitude.values.nominal.m_as(u.rad), psi, atol=3e-15, rtol=0
    )
    expected_longitude = np.tile(np.deg2rad([30, 120, 30]), len(LAT))
    np.testing.assert_allclose(
        result.geocentric_longitude.values.nominal.m_as(u.rad),
        expected_longitude,
        atol=3e-15,
        rtol=0,
    )
    assert result.local_frames[0].pole_longitude.m_as(u.deg) == pytest.approx(30)
    assert result.local_frames[1].pole_longitude.m_as(u.deg) == pytest.approx(120)
    assert result.local_frames[-1].pole_longitude.m_as(u.deg) == pytest.approx(30)
    # At intermediate latitude the geocentric angle is not the input
    # geodetic angle; both surfaces retain the same geodetic NED axes.
    assert abs(psi[3] - pi / 4) > 0.05
    if sphere:
        np.testing.assert_allclose(rad, 12.0, atol=3e-14, rtol=0)
        assert h[0] == pytest.approx(4.0) and h[6] == pytest.approx(2.0)
    else:
        assert rad[0] == pytest.approx(10.0) and rad[6] == pytest.approx(12.0)


def test_variable_resolved_height_masks_and_shared_responses():
    ids = ("a", "b", "c", "d", "e", "f")
    mask = np.array([[False, True, False], [False, False, False]])
    terrain = np.array([1.0, 2.0, np.nan, 4.0, 5.0, 6.0])
    # Offsets at an explicitly missing terrain node are not observed.
    offset = np.array([0.0, 1.0, np.nan, 2.0, -3.0, 0.0])
    resolved = _resolve_computation_heights(
        ids,
        policy="topography",
        target=REF,
        topography=(ids, terrain * u.m, REF, [False, False, True, False, False, False]),
        offset=offset * u.m,
        surface="signed",
    )
    kw = dict(
        ids=ids,
        ellipsoid=ELL,
        reference=REF,
        frame="F",
        epoch=EPOCH,
        surface="ellipsoid",
        mask=mask,
    )
    result = _evaluation_surface(
        [45, 0] * u.deg, [30, 60, 90] * u.deg, height=resolved, **kw
    )
    assert result.ids == ids and result.mask == (False, True, True, False, False, False)
    assert result.sites.ids == ("a", "d", "e", "f")
    assert result.local_frames[1] is result.local_frames[2] is None
    np.testing.assert_array_equal(
        result.effective_height.active.values.nominal.m_as(u.m), [1, 6, 2, 6]
    )
    expected = [
        independent(np.deg2rad(phi), np.deg2rad(lon), h)[1]
        for phi, lon, h in [(45, 30, 1), (0, 30, 6), (0, 60, 2), (0, 90, 6)]
    ]
    np.testing.assert_allclose(
        result.sites.xyz.nominal.m_as(u.m).reshape(-1, 3), expected, atol=3e-14, rtol=0
    )
    # The same uncertain height is explicitly shared across all active sites.
    shared = Height(Quantity(2 * u.m, uncertainty=0.1), REF)
    common = _evaluation_surface(
        [45, 0] * u.deg, [30, 60, 90] * u.deg, height=shared, **kw
    )
    q = common.effective_height.active.values
    np.testing.assert_allclose(
        q.covariance(q).m_as(u.m**2), np.full((5, 5), 0.01), atol=3e-16, rtol=0
    )
    radius = common.geocentric_radius.active.values
    assert radius.uncertainty.std.m_as(u.m)[-1] == pytest.approx(0.1, abs=1e-15)
    assert 0 < radius.uncertainty.std.m_as(u.m)[0] < 0.1


def test_all_masked_and_invalid_declarations():
    kw = dict(KW, surface="ellipsoid", height=Height(0 * u.m, REF))
    masked = _evaluation_surface(
        LAT * u.deg, LON * u.deg, **(kw | {"mask": np.ones((4, 3), bool)})
    )
    assert masked.sites is None
    assert all(masked.mask) and all(f is None for f in masked.local_frames)
    assert masked.effective_height.mask == masked.mask
    for change in (
        {"ids": IDS[::-1][:-1]},
        {"mask": np.zeros((4, 3), int)},
        {"mask": np.ma.array(np.zeros((4, 3), bool), mask=True)},
        {
            "height": Height(
                0 * u.m, VerticalReference("orthometric", "F oblate", "zero-tide")
            )
        },
        {"height": Height([0, 1] * u.m, REF)},
        {"radius": 12 * u.m},
        {"surface": "sphere", "height": None, "radius": 0 * u.m},
        {"surface": "sphere", "height": None, "radius": 1 * u.m},
    ):
        with pytest.raises(ValueError):
            _evaluation_surface(LAT * u.deg, LON * u.deg, **(kw | change))
    with pytest.raises(ValueError):
        _evaluation_surface([91, 45, 0, -90] * u.deg, LON * u.deg, **kw)


def test_earth_scale_fixed_radius():
    # Constant geocentric sphere intersects the oblate reference along
    # the labelled geodetic normals. Signed ellipsoidal heights differ.
    ellipsoid = Ellipsoid("earth", "Earth", 6378137 * u.m, 1 / 298.257223563)
    reference = VerticalReference("ellipsoidal", "earth F", "zero-tide")
    phi = np.deg2rad([0.0, 45.0, 90.0])
    result = _evaluation_surface(
        phi * u.rad,
        [20] * u.deg,
        ids=("eq", "mid", "pole"),
        ellipsoid=ellipsoid,
        reference=reference,
        frame="F",
        epoch=EPOCH,
        surface="sphere",
        radius=6371000 * u.m,
        mask=[[False], [False], [False]],
    )
    a = 6378137.0
    e2 = ellipsoid.flattening * (2 - ellipsoid.flattening)
    n = a / np.sqrt(1 - e2 * np.sin(phi) ** 2)
    p = np.stack([n * np.cos(phi), n * (1 - e2) * np.sin(phi)], axis=-1)
    unit = np.stack([np.cos(phi), np.sin(phi)], axis=-1)
    along = np.sum(p * unit, axis=1)
    expected = -along + np.sqrt(along**2 + 6371000.0**2 - np.sum(p * p, axis=1))
    np.testing.assert_allclose(
        result.effective_height.values.nominal.m_as(u.m), expected, atol=2e-8, rtol=0
    )
    np.testing.assert_allclose(
        result.geocentric_radius.values.nominal.m_as(u.m), 6371000.0, atol=2e-8, rtol=0
    )
    assert expected[0] < 0 < expected[-1]
