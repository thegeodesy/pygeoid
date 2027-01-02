import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch

from pygeoid.models import GravityModel
from pygeoid.models._body_axes import _body_axes

# About 200 binary64 ulps at the largest radius (4 km), allowing trig and
# ellipsoidal inverse arithmetic without admitting a sign or order reversal.
_METRES = 1e-10
_RADIANS = 5e-14


def _settings():
    body = "Synthetic retrograde body"
    return dict(
        model=GravityModel(
            name="Synthetic field",
            body=body,
            frame="F",
            tide_system=None,
            gm=3e7 * u.m**3 / u.s**2,
            radius=4 * u.km,
            coefficients=Harmonics([1], [0]),
        ),
        ids=["a", "b"],
        angles=[[30, 45], [-120, -30]] * u.deg,
        axis_order="lon-lat",
        vertical=[0, 0.25] * u.km,
        latitude_kind="planetographic",
        longitude_direction="west",
        ellipsoid=Ellipsoid("Reference", body, 2 * u.km, 0.125),
        frame="F",
        epoch=Epoch(2451545, scale="tt"),
        spin=-2 * u.deg / u.day,
    )


def _xyz(result):
    return np.array([point.xyz.nominal.m_as(u.m) for point in result[1]])


def test_oblate_planetographic_normal_and_planetocentric_inverse():
    options = _settings()
    result = _body_axes(**options)
    assert result[0] == ("a", "b")
    assert result[2] == options["spin"]
    assert result[3].m_as(u.rad / u.s) == pytest.approx(
        2 * np.pi / (180 * 86400), rel=3e-15
    )
    phi = np.deg2rad([45, -30])
    lam = np.deg2rad([-30, 120])
    h = np.array([0, 250])
    a, b = 2000, 1750
    # Parametric point at the intersection of the normal with the ellipsoid,
    # found by maximising the support function in that normal direction.
    support = np.hypot(a * np.cos(phi), b * np.sin(phi))
    p = a**2 * np.cos(phi) / support + h * np.cos(phi)
    z = b**2 * np.sin(phi) / support + h * np.sin(phi)
    expected = np.column_stack([p * np.cos(lam), p * np.sin(lam), z])
    np.testing.assert_allclose(_xyz(result), expected, rtol=0, atol=_METRES)
    assert all(
        point.ellipsoid == options["ellipsoid"]
        and point.frame == options["frame"]
        and point.epoch == options["epoch"]
        for point in result[1]
    )

    # Derive centre-distance and planetocentric latitude independently;
    # feed them in the opposite column and longitude convention.
    centric = np.arctan2(z, p)
    radii = np.hypot(z, p)
    assert abs(centric[0] - phi[0]) > 0.1
    restored = _body_axes(
        **(
            options
            | dict(
                angles=np.column_stack([centric, lam]) * u.rad,
                axis_order="lat-lon",
                vertical=radii * u.m,
                latitude_kind="planetocentric",
                longitude_direction="east",
                spin=2 * u.deg / u.day,
            )
        )
    )
    np.testing.assert_allclose(_xyz(restored), expected, rtol=0, atol=_METRES)
    for point, alpha, longitude, height in zip(restored[1], phi, lam, h, strict=True):
        assert point.geodetic.latitude.nominal.m_as(u.rad) == pytest.approx(
            alpha, abs=_RADIANS, rel=0
        )
        assert point.geodetic.longitude.nominal.m_as(u.rad) == pytest.approx(
            longitude, abs=_RADIANS, rel=0
        )
        assert point.geodetic.height.nominal.m_as(u.m) == pytest.approx(
            height, abs=_METRES, rel=0
        )


def test_sphere_seam_poles_and_retrograde():
    options = _settings()
    sphere = Ellipsoid("Sphere", options["model"].body, 2 * u.km, 0)
    angles = np.array([[0, 0], [0, 360], [30, 180], [30, -180], [90, 17], [-90, -60]])
    h = np.array([0, 0, 100, 100, 200, 300])
    options |= dict(
        ids=[str(i) for i in range(len(angles))],
        angles=angles * u.deg,
        axis_order="lat-lon",
        vertical=h * u.m,
        ellipsoid=sphere,
    )
    xyz = _xyz(_body_axes(**options))
    expected = np.array(
        [
            [2000, 0, 0],
            [2000, 0, 0],
            [-2100 * np.sqrt(3) / 2, 0, 1050],
            [-2100 * np.sqrt(3) / 2, 0, 1050],
            [0, 0, 2200],
            [0, 0, -2300],
        ]
    )
    np.testing.assert_allclose(xyz, expected, rtol=0, atol=_METRES)
    for direction in ("east", "west"):
        for spin in (-2, 2):
            centric = _body_axes(
                **(
                    options
                    | dict(
                        longitude_direction=direction,
                        latitude_kind="planetocentric",
                        vertical=(2000 + h) * u.m,
                        spin=spin * u.deg / u.day,
                    )
                )
            )
            np.testing.assert_allclose(_xyz(centric), expected, rtol=0, atol=_METRES)
            assert centric[2].magnitude == spin
    np.testing.assert_array_equal(xyz[-2:, :2], np.zeros((2, 2)))


@pytest.mark.parametrize(
    "changes",
    [
        {"axis_order": None},
        {"axis_order": "implicit"},
        {"latitude_kind": None},
        {"longitude_direction": None},
        {"spin": None},
        {"frame": "Other"},
        {"epoch": None},
        {"ellipsoid": (2 * u.km, 1.9 * u.km, 1.8 * u.km)},
        {"ellipsoid": Ellipsoid("Wrong", "Different body", 2 * u.km, 0.125)},
        {"angles": [[30, 45], [-120, -30]]},
        {"angles": [30, 45] * u.deg},
        {"angles": [[30, 45], [-120, 91]] * u.deg},
        {"angles": [[30, 45], [np.nan, -30]] * u.deg},
        {
            "angles": u.Quantity(
                np.ma.array(
                    [[30, 45], [-120, -30]], mask=[[False, False], [True, False]]
                ),
                u.deg,
            )
        },
        {"ids": ["a", "a"]},
        {"latitude_kind": "planetocentric", "vertical": [1, 0] * u.m},
    ],
)
def test_invalid_geometry_and_explicit_conventions(changes):
    with pytest.raises((TypeError, ValueError)):
        _body_axes(**(_settings() | changes))
