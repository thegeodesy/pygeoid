import numpy as np
import pytest
from astropy import units as u
from astropy.constants import g0
from astropy.coordinates import (
    ITRS,
    CartesianRepresentation,
    Latitude,
    Longitude,
    SphericalRepresentation,
    solar_system_ephemeris,
)
from astropy.time import Time
from astropy.utils import data, iers
from astropy.utils.masked import Masked
from numpy.testing import assert_allclose
from thegeodesy import u as shared
from thegeodesy.data import IERSTable, ObservationVector
from thegeodesy.fields import FieldSites
from thegeodesy.geometry import Ellipsoid, Position, Site
from thegeodesy.metrology import Quantity
from thegeodesy.referencing import EarthOrientation, Epoch

from pygeoid.conventions import units
from pygeoid.conventions.constants import de440, iers2010
from pygeoid.earth.tides import laplace
from pygeoid.earth.tides.laplace import LaplaceTidalEquation
from pygeoid.reductions import tide_reduction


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


@pytest.mark.parametrize(
    "options",
    [
        {"bodies": ["Earth"]},
        {"bodies": ["Pluto"]},
        {"bodies": ["unknown"]},
        {"parts": ["unknown"]},
        {"love": {"k": 0.3, "h": 0.6}},
    ],
)
def test_invalid_model_rejected_before_body_lookup(options):
    with pytest.raises(ValueError):
        LaplaceTidalEquation(**options)


def test_apparent_lookup_stays_offline_and_preserves_selection(monkeypatch):
    epoch = Time("2017-06-10", scale="tt")
    lookup = laplace.get_body
    calls = []

    def check_lookup(body, time, *, ephemeris):
        assert not iers.conf.auto_download
        assert not data.conf.allow_internet
        calls.append((body, ephemeris))
        if ephemeris == "missing.bsp":
            raise FileNotFoundError(ephemeris)
        return lookup(body, time, ephemeris=ephemeris)

    def forbid_selection(*args, **kwargs):
        pytest.fail("Changed the global ephemeris")

    monkeypatch.setattr(solar_system_ephemeris, "set", forbid_selection)
    monkeypatch.setattr(laplace, "get_body", check_lookup)
    with (
        iers.conf.set_temp("auto_download", True),
        data.conf.set_temp("allow_internet", True),
    ):
        default = LaplaceTidalEquation()._get_bodies(epoch)
        explicit = LaplaceTidalEquation(ephemeris="builtin")._get_bodies(epoch)
        assert iers.conf.auto_download and data.conf.allow_internet
        for left, right in zip(default, explicit, strict=True):
            np.testing.assert_array_equal(left.cartesian.xyz, right.cartesian.xyz)

        with pytest.raises(ValueError, match="same ephemeris"):
            LaplaceTidalEquation(ephemeris="missing.bsp")._get_bodies(epoch)
        assert iers.conf.auto_download and data.conf.allow_internet

        monkeypatch.setattr(solar_system_ephemeris, "get", lambda: "missing.bsp")
        with pytest.raises(FileNotFoundError, match="missing.bsp"):
            LaplaceTidalEquation(ephemeris="missing.bsp")._get_bodies(epoch)
        assert iers.conf.auto_download and data.conf.allow_internet

    assert calls == [
        ("moon", None),
        ("sun", None),
        ("moon", "builtin"),
        ("sun", "builtin"),
        ("moon", "missing.bsp"),
    ]


def test_simultaneous_and_apparent_positions_at_leap_second(monkeypatch):
    # Give both transformations the same synthetic pole and UT1 series.
    days = [57753, 57754, 57755]
    x, y = [0.1] * 3, [0.3] * 3
    dut1 = [-0.409, 0.590, 0.589]
    table = IERSTable(
        "IERS B", "synthetic", "0" * 64, days, x, y, dut1, ["B"] * 3, ["B"] * 3
    )
    local = iers.IERS_B(
        dict(MJD=days * u.d, PM_x=x * u.arcsec, PM_y=y * u.arcsec, UT1_UTC=dut1 * u.s)
    )
    stamp = "2016-12-31T23:59:60"
    station = (Time(stamp, scale="utc"), 39.5 * u.deg, -105 * u.deg, 6371 * u.km)
    point = Position.from_spherical(
        39.5 * shared.deg,
        -105 * shared.deg,
        6371 * shared.km,
        ellipsoid=Ellipsoid("sphere", "Earth", 6371 * shared.km, 0),
        frame="ITRS",
        epoch=Epoch.from_iso(stamp, scale="utc"),
    )
    sites = FieldSites({"visit": Site("pier", point)})
    rows = ObservationVector(sites.ids, Quantity.exact([0] * shared.uGal))

    model = LaplaceTidalEquation(ephemeris="builtin")
    with iers.earth_orientation_table.set(local):
        apparent = model.gravity(*station).to_value(u.uGal)
    reduction = tide_reduction(
        rows,
        sites,
        ephemeris="erfa",
        ut1=EarthOrientation(table),
        pole=EarthOrientation(table, component="pole"),
    )
    geometric = reduction.source_effect.values.nominal.m_as(shared.uGal)[0]

    # Independent geometric control at this instant. JPL DE440s Moon and
    # Sun vectors from thegeodesy 0.0.19 (tests/test_body_positions.py),
    # rotated with ERFA c2t06a, then projected as GM*r*(1-3*cos²)/d³
    # with factor 1.1563. Allow 0.006 microgal for the change of ephemeris.
    # Here the lunar distance differs by 1.08 km or less and the cosine
    # by < 1.2e-5. The 60.3 microgal scale times 6*(|dd|/d + |dcos|)
    # bounds their combined effect. The solar difference is < 2e-6 microgal.
    assert_allclose(geometric, 64.0691598, rtol=0, atol=0.006)

    # This model difference is about +0.00577 microgal here. The wide
    # interval distinguishes the two conventions without testing the
    # ephemerides' absolute accuracy or freezing a particular Astropy build.
    assert 0.004 < geometric - apparent < 0.008

    # Substituting the simultaneous vectors in the legacy calculation
    # isolates the change in geometry. Allow binary64 round-off in the
    # projections and unit conversions at the 100 microgal scale.
    vectors = reduction.source_positions.vectors
    bodies = [
        ITRS(
            CartesianRepresentation(vectors[name].m_as(shared.m)[0] * u.m),
            obstime=station[0],
        )
        for name in model.bodies
    ]
    monkeypatch.setattr(model, "_get_bodies", lambda time: bodies)
    same = model.gravity(*station).to_value(u.uGal)
    assert_allclose(same, geometric, rtol=0, atol=2e-11)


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

    horizontal = np.hypot(northward, eastward)
    check(tide.tilt(*station), height / radius, -0.6947 * horizontal)
    check(tide.tilt(*station, elastic=False), height / radius, horizontal)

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


def test_signed_response_and_equilibrium(monkeypatch):
    tide = LaplaceTidalEquation(
        bodies=["moon"],
        love={"h": 0.5, "l": 0.25, "k": 0.2},
        gravimetric_factor=1.3,
        diminishing_factor=-0.4,
    )
    # At x = 2 m, a source on the xy bisector with GM/d³ = 1 s⁻²
    # gives V = 1 m²/s² and (radial, east) acceleration (1, 3) m/s².
    moon = ITRS(SphericalRepresentation(45 * u.deg, 0 * u.deg, 1 * u.km))
    monkeypatch.setattr(tide, "_get_bodies", lambda time: [moon])
    tide.bodies_gm = [1 * u.km**3 / u.s**2]
    station = (Time("2020-01-01"), 0 * u.rad, 0 * u.deg, 200 * u.cm)
    g = 1000 * u.cm / u.s**2
    east = np.pi / 2 * u.rad

    # Allow for trigonometric rounding and SI conversions.
    def check(actual, expected):
        assert_allclose(actual.value, expected, rtol=1e-14, atol=1e-15)

    check(tide.gravity(*station), -1.3)
    check(tide.gravity(*station, elastic=False), -1)
    check(tide.deformation_potential(*station), 0.2)
    check(tide.geoidal_height(*station, g), 0.12)
    check(tide.physical_height(*station, g), 0.04)
    check(tide.displacement(*station, g), [0, 0.15, 0.05])
    check(tide.displacement(*station, g, False), [0, 0.6, 0.1])
    check(tide.tilt(*station, east, g), -0.12)
    check(tide.tilt(*station, None, g), 0.12)
    check(tide.tilt(*station, east, g, False), -0.3)
    check(tide.tilt(*station, None, g, False), 0.3)
    check(tide.physical_height_difference(*station, east, 0.01 * u.km, g), 1.2)

    # Only None substitutes the combinations of the supplied Love numbers.
    derived = LaplaceTidalEquation(
        bodies=tide.bodies,
        love=tide.love,
        gravimetric_factor=None,
        diminishing_factor=None,
    )
    derived.bodies_gm = tide.bodies_gm
    monkeypatch.setattr(derived, "_get_bodies", tide._get_bodies)
    check(derived.gravity(*station), -1.2)
    check(derived.tilt(*station, east, g), 0.21)
    check(derived.physical_height(*station, g), -0.07)


def test_polar_meridians_and_broadcast_epochs(monkeypatch):
    tide = LaplaceTidalEquation(bodies=["sun", "moon"], parts=["tesseral"])
    epochs = Time(["2020-01-01", "2020-01-02"])
    # Only the xz source contributes. Doubling its distance divides the
    # horizontal acceleration by eight. Swapping GMs would double it.
    sun = ITRS(SphericalRepresentation(0 * u.deg, 45 * u.deg, [100, 200] * u.m))
    moon = ITRS(SphericalRepresentation(0 * u.deg, 0 * u.deg, 100 * u.m))
    tide.bodies_gm = [1e6 * u.m**3 / u.s**2, 0.002 * u.km**3 / u.s**2]
    calls = []

    def sources(time):
        calls.append(time)
        return [sun, moon]

    monkeypatch.setattr(tide, "_get_bodies", sources)
    station = (epochs, 90 * u.deg, [[0], [90]] * u.deg, 2 * u.m)
    displacement = tide.displacement(*station, 10 * u.m / u.s**2, False)
    assert len(calls) == 1
    assert displacement.shape == (3, 2, 2)
    # A quarter turn moves the same negative projection from north to east.
    expected = np.array([[-0.6, 0], [0, -0.6], [0, 0]])[..., None] / [1, 8]
    assert_allclose(displacement.value, expected, rtol=1e-14, atol=1e-15)
    assert np.all(tide.potential_lon_derivative(*station).value == 0)
    assert_allclose(tide.gradient(*station).value, [[3, 0.375]] * 2, rtol=1e-14)
    assert len(calls) == 3


@pytest.mark.parametrize(
    ("parts", "expected"),
    [
        (["zonal"], 0.25),
        (["sectorial"], 0.75),
        (["tesseral"], 0),
        (["sectorial", "zonal"], 1),
        (["sectorial", "sectorial"], 0.75),
        ([], 0),
    ],
)
def test_equatorial_orders(monkeypatch, parts, expected):
    tide = LaplaceTidalEquation(bodies=["moon"], parts=parts)
    moon = ITRS(SphericalRepresentation(0 * u.deg, 0 * u.deg, 100 * u.m))
    monkeypatch.setattr(tide, "_get_bodies", lambda time: [moon])
    tide.bodies_gm = [1e6 * u.m**3 / u.s**2]
    # At zero separation the zonal share is P2(0)² and the tesseral vanishes.
    value = tide.potential(Time("2020-01-01"), 0 * u.deg, 0 * u.deg, 1 * u.m)
    assert value.value == expected


def test_paired_missing_samples(monkeypatch):
    tide = LaplaceTidalEquation(bodies=["moon"])
    epoch = Time(["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"])
    epoch[1] = np.ma.masked
    lat = Masked([0.0, 0.0, 999.0, np.nan] * u.deg, mask=[0, 0, 1, 0])
    moon = ITRS(SphericalRepresentation(0 * u.deg, 0 * u.deg, 100 * u.m))
    monkeypatch.setattr(tide, "_get_bodies", lambda time: [moon])
    tide.bodies_gm = [1e6 * u.m**3 / u.s**2]

    result = tide.displacement(
        epoch, lat=lat, lon=0 * u.deg, r=1 * u.m, gravity=10 * u.m / u.s**2
    )

    assert result.shape == (3, 4)
    np.testing.assert_array_equal(result.mask, [[False, True, True, False]] * 3)
    assert np.isnan(result[:, 3]).all()
    # At the sublunar point V = 1 m²/s². Only h V/g remains.
    assert_allclose(result[:, 0].value, [0, 0, 0.06078], rtol=2e-15)


def test_repeated_source_and_reference_gravity_array(monkeypatch):
    tide = LaplaceTidalEquation(bodies=["moon", "moon"])
    moon = ITRS(SphericalRepresentation(0 * u.deg, 0 * u.deg, 100 * u.m))
    monkeypatch.setattr(tide, "_get_bodies", lambda time: [moon, moon])
    tide.bodies_gm = np.array([1e6, 2e6]) * u.m**3 / u.s**2
    station = (Time("2020-01-01"), 0 * u.deg, 0 * u.deg, 1 * u.m)
    gravity = [10, 12] * u.m / u.s**2

    displacement = tide.displacement(*station, gravity=gravity, elastic=False)

    # The two sources give an equilibrium displacement of (1 + 2)/g metres.
    assert_allclose(displacement.value, [[0, 0], [0, 0], [0.3, 0.25]], rtol=2e-15)
    tide.parts = []
    np.testing.assert_array_equal(tide.displacement(*station, gravity).value, 0)


def test_latitude_factors_affect_only_the_selected_response(monkeypatch):
    lat = Masked([0.0, 10.0, np.nan] * u.deg, mask=[False, True, False])
    love = {
        "h": iers2010.h2_love_number(lat),
        "l": iers2010.l2_shida_number(lat),
        "k": 0.3,
    }
    tide = LaplaceTidalEquation(bodies=["moon"], love=love)
    moon = ITRS(SphericalRepresentation(0 * u.deg, 0 * u.deg, 100 * u.m))
    monkeypatch.setattr(tide, "_get_bodies", lambda time: [moon])
    tide.bodies_gm = [1e6 * u.m**3 / u.s**2]
    station = (Time("2020-01-01"), 0 * u.deg, 0 * u.deg, 1 * u.m)

    displacement = tide.displacement(*station, 10 * u.m / u.s**2)

    np.testing.assert_array_equal(displacement.mask, [[False, True, False]] * 3)
    assert np.isnan(displacement[:, 2]).all()
    assert_allclose(displacement[:, 0].value, [0, 0, 0.06081], rtol=2e-15)
    assert tide.geoidal_height(*station).shape == ()
    assert tide.gravity(*station).shape == ()


def test_empty_selection_and_poles_in_equivalent_units(monkeypatch):
    tide = LaplaceTidalEquation(bodies=["moon"])
    moon = ITRS(SphericalRepresentation(0 * u.deg, 0 * u.deg, 100 * u.m))
    monkeypatch.setattr(tide, "_get_bodies", lambda time: [moon])
    epoch = Time("2020-01-01")
    station = (epoch, [] * u.deg, 20 * u.deg, 1 * u.m)
    assert tide.potential(*station).shape == (0,)
    assert tide.displacement(*station).shape == (3, 0)

    for lat in (np.array([90, -90], dtype=np.float32) * u.deg, 100 * u.Unit("0.9 deg")):
        value = tide.potential_lon_derivative(epoch, lat, 20 * u.deg, 1 * u.m)
        np.testing.assert_array_equal(value.value, 0)
