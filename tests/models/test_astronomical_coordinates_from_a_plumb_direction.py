import numpy as np
import pytest
from thegeodesy.geometry import Ellipsoid, LocalFrame, paired_sites
from thegeodesy.referencing import Epoch

from pygeoid import u
from pygeoid.models._astronomical_deflection import astronomical_deflection


def frame(lat, lon, axes="NED"):
    point = paired_sites(
        ["site"],
        [lat] * u.deg,
        [lon] * u.deg,
        [85] * u.m,
        ellipsoid=Ellipsoid("E", "Earth", 6371 * u.km, 0.003),
        frame="F",
        epoch=Epoch(2451545, scale="tt"),
    )[0]
    return LocalFrame(
        point.position,
        axes=axes,
        pole_longitude=lon * u.deg if abs(lat) == 90 else None,
    )


def direction(lat, lon):
    p, lam = np.deg2rad([lat, lon])
    return np.array([np.cos(p) * np.cos(lam), np.cos(p) * np.sin(lam), np.sin(p)])


@pytest.mark.parametrize(
    "lon,astronomical_lon,offset", [(179, -178, 3), (-179, 178, -3)]
)
def test_dateline(lon, astronomical_lon, offset):
    f = frame(37, lon)
    v = direction(40, astronomical_lon)
    for axes, components in (("cartesian", v), ("local", f.matrix @ v)):
        result = astronomical_deflection(components, frame=f, axes=axes)
        assert result.latitude.m_as(u.deg) == pytest.approx(40, abs=1e-12)
        assert result.latitude_offset.m_as(u.deg) == pytest.approx(3, abs=1e-12)
        assert result.longitude.m_as(u.deg) == pytest.approx(
            astronomical_lon, abs=1e-12
        )
        assert result.longitude_offset.m_as(u.deg) == pytest.approx(offset, abs=1e-12)


@pytest.mark.parametrize("axes", ["NED", "ENU"])
def test_signed_derivative(axes):
    f = frame(37, -100, axes)
    v = f.matrix @ direction(41, -97) * 2.0
    result = astronomical_deflection(v, frame=f, axes="local")
    eps = 1e-5
    numeric = []
    for d in np.eye(3) * eps:
        hi = astronomical_deflection(v + d, frame=f, axes="local")
        lo = astronomical_deflection(v - d, frame=f, axes="local")
        numeric.append([(hi[i] - lo[i]).m_as(u.rad) / (2 * eps) for i in (2, 3)])
    np.testing.assert_allclose(
        np.array(numeric).T,
        [result.latitude_jacobian, result.longitude_offset_jacobian],
        rtol=0,
        atol=5e-10,
    )
    # Scaling an upward vector leaves both astronomical angles unchanged.
    assert result.latitude_jacobian @ v == pytest.approx(0, abs=2e-15)
    assert result.longitude_jacobian @ v == pytest.approx(0, abs=2e-15)


@pytest.mark.parametrize("sign", [-1, 1])
def test_axis_and_polar_meridian(sign):
    f = frame(sign * 90, 33)
    result = astronomical_deflection([0, 0, sign], frame=f, axes="cartesian")
    assert result.latitude.m_as(u.deg) == pytest.approx(sign * 90)
    assert result.longitude is result.longitude_offset is None
    assert result.latitude_jacobian is result.longitude_jacobian is None
    tilted = astronomical_deflection(
        direction(sign * 88, 35), frame=f, axes="cartesian"
    )
    assert tilted.longitude.m_as(u.deg) == pytest.approx(35)
    assert tilted.longitude_offset is tilted.longitude_offset_jacobian is None


def test_invalid_and_branch_cut():
    f = frame(0, 0)
    result = astronomical_deflection([-1, 0, 0], frame=f, axes="cartesian")
    assert result.longitude_offset.m_as(u.deg) == pytest.approx(-180)
    assert result.longitude_jacobian is result.longitude_offset_jacobian is None
    for v in ([0, 0, 0], [0, 1], [1, np.nan, 0], np.ma.array([1, 0, 0])):
        with pytest.raises(ValueError):
            astronomical_deflection(v, frame=f, axes="cartesian")


def test_small_signed_longitude_and_nearly_axial_cartesian_direction():
    origin = frame(0, 0)
    for y in (-1e-18, 1e-18):
        angles = astronomical_deflection([1, y, 0], frame=origin, axes="cartesian")
        assert angles.longitude_offset.m_as(u.rad) == y
    # Rescaling by the vertical component would erase both horizontal ones.
    angles = astronomical_deflection(
        [1e-18, 1e-18, 1e308], frame=origin, axes="cartesian"
    )
    assert angles.longitude.m_as(u.rad) == pytest.approx(np.pi / 4)
    np.testing.assert_allclose(angles.longitude_jacobian, [-5e17, 5e17, 0], rtol=1e-15)
