import numpy as np
import pytest
from astropy import units as u
from astropy.constants import g0
from astropy.coordinates import (
    ITRS,
    Latitude,
    Longitude,
    SphericalRepresentation,
    solar_system_ephemeris,
)
from astropy.time import Time
from astropy.utils import iers
from numpy.testing import assert_allclose

from pygeoid.conventions import units
from pygeoid.conventions.constants import de440, iers2010
from pygeoid.earth.tides.laplace import LaplaceTidalEquation


@pytest.fixture(autouse=True)
def offline_ephemeris():
    with (
        solar_system_ephemeris.set("builtin"),
        iers.conf.set_temp("auto_download", False),
    ):
        yield


def test_laplace_defaults():
    tides = LaplaceTidalEquation()

    assert tides.ephemeris is None
    assert tides.bodies == ["moon", "sun"]
    moon, sun = tides.bodies_gm
    assert moon is de440.GM_moon
    assert sun is de440.GM_sun
    assert tides.parts == ["zonal", "tesseral", "sectorial"]
    assert tides.love == iers2010.DEGREE2_LOVE_NUMBERS
    assert tides.gravimetric_factor == 1.1563
    assert tides.diminishing_factor == 0.6947


def test_factors_derived_from_nominal_love_numbers():
    tides = LaplaceTidalEquation(gravimetric_factor=None, diminishing_factor=None)

    # 1 + h - 3k/2 and 1 + k - h for h = 0.6078 and k = 0.29525.
    assert_allclose(tides.gravimetric_factor.value, 1.164925, rtol=1e-15)
    assert_allclose(tides.diminishing_factor.value, 0.68745, rtol=1e-15)


@pytest.mark.parametrize(
    ("latitude", "declination", "hour_angle"),
    [
        (0, 30, 0),  # Zonal potential and inward gravity.
        (0, 0, 45),  # Eastward derivative with zero northward derivative.
        (45, 30, 0),  # Zonal latitude derivative.
        (-35, 20, -60),  # Eastward scale factor away from the equator.
    ],
)
def test_degree_two_fixed_moon(monkeypatch, latitude, declination, hour_angle):
    tide = LaplaceTidalEquation(bodies=["moon"])
    epoch = Time("2017-06-10", scale="tt")
    radius = 6_378_136.3 * u.m
    distance = 384_400 * u.km
    position = SphericalRepresentation(0 * u.deg, declination * u.deg, distance)
    moon = ITRS(position, obstime=epoch)
    monkeypatch.setattr(tide, "_get_bodies", lambda time: [moon])
    station = (epoch, latitude * u.deg, hour_angle * u.deg, radius)

    # In Earth-fixed Cartesian axes the degree-two potential is proportional
    # to (3 (e · x)² - |x|²) / 2 for station vector x and unit body vector e.
    # Differentiate before projecting onto the station's local axes.
    phi, delta, lon = np.deg2rad([latitude, declination, hour_angle])
    body = np.array([np.cos(delta), 0, np.sin(delta)])
    up = np.array([np.cos(phi) * np.cos(lon), np.cos(phi) * np.sin(lon), np.sin(phi)])
    east = np.array([-np.sin(lon), np.cos(lon), 0])
    north = np.cross(up, east)
    cosine = body @ up
    potential = (3 * cosine**2 - 1) / 2
    gradient = 3 * cosine * body - up
    radial = gradient @ up
    northward = gradient @ north
    eastward = gradient @ east

    # Normalise to order unity so an absolute tolerance covers binary64
    # rounding in the short expressions and unit conversions, even at zero.
    scale = de440.GM_moon * radius**2 / distance**3
    acceleration = scale / radius
    height = scale / g0

    def check(value, unit_scale, expected):
        actual = (value / unit_scale).to_value(u.one)
        assert_allclose(actual, expected, rtol=0, atol=1e-13)

    check(tide.potential(*station), scale, potential)
    check(tide.potential_lat_derivative(*station), scale, northward)
    check(tide.potential_lon_derivative(*station), scale, eastward * np.cos(phi))
    check(tide.potential_r_derivative(*station), acceleration, radial)
    check(tide.gradient(*station), acceleration, np.linalg.norm(gradient))
    check(tide.deformation_potential(*station), scale, 0.29525 * potential)
    check(tide.gravity(*station, elastic=False), acceleration, -radial)
    check(tide.gravity(*station), acceleration, -1.1563 * radial)
    check(tide.geoidal_height(*station), height, 1.29525 * potential)
    check(tide.physical_height(*station), height, -0.6947 * potential)
    check(
        tide.displacement(*station),
        height,
        [0.0847 * northward, 0.0847 * eastward, 0.6078 * potential],
    )

    length = 1 * u.km
    for azimuth, component in [(0 * u.deg, northward), (90 * u.deg, eastward)]:
        check(tide.tilt(*station, azimuth), height / radius, 0.6947 * component)
        check(
            tide.physical_height_difference(*station, azimuth, length),
            length * height / radius,
            -0.6947 * component,
        )


@pytest.mark.parametrize(
    ("method", "unit", "defaults"),
    [
        ("potential", units.m2_per_s2, {}),
        ("potential_lat_derivative", units.m2_per_s2, {}),
        ("potential_lon_derivative", units.m2_per_s2, {}),
        ("potential_r_derivative", units.m_per_s2, {}),
        ("gradient", units.m_per_s2, {}),
        ("displacement", u.m, {"gravity": g0, "elastic": True}),
        ("deformation_potential", units.m2_per_s2, {}),
        ("gravity", units.m_per_s2, {"elastic": True}),
        ("tilt", u.one, {"azimuth": None, "gravity": g0, "elastic": True}),
        ("geoidal_height", u.m, {"gravity": g0}),
        ("physical_height", u.m, {"gravity": g0}),
        ("physical_height_difference", u.m, {"gravity": g0}),
    ],
)
def test_astropy_time_and_angles(method, unit, defaults):
    tide = LaplaceTidalEquation(bodies=["Moon"], ephemeris="builtin")
    evaluate = getattr(tide, method)
    epochs = Time(["2019-02-11T12:15:00", "2019-02-11T13:20:00"], scale="utc")
    latitude = Latitude([30, 45], unit=u.deg)
    longitude = Longitude([-0.25, 0.125], unit=units.rev)
    radii = [6378, 6371] * u.km
    extra = (45 * u.deg, 1 * u.km) if method == "physical_height_difference" else ()

    batch = evaluate(epochs, latitude, longitude, radii, *extra)
    components = (3,) if method == "displacement" else ()
    assert isinstance(batch, u.Quantity)
    assert batch.unit == unit
    assert batch.shape == (*components, 2)
    assert np.isfinite(batch.value).all()

    # Compare equivalent epochs and angles, allowing for round-off in
    # time-scale conversion, angular wrapping and the ephemeris transform.
    for index, epoch in enumerate(epochs.tt):
        lat = (np.pi / 6, np.pi / 4)[index] * u.rad
        lon = (-90, 45)[index] * u.deg
        radius = radii[index].to(u.m)
        scalar = evaluate(epoch, lat, lon, radius, *extra, **defaults)
        assert isinstance(scalar, u.Quantity)
        assert scalar.unit == unit
        assert scalar.shape == components
        assert_allclose(batch.value[..., index], scalar.value, rtol=1e-11)
