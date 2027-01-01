import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch

from pygeoid.models import GravityModel
from pygeoid.models._regular_sampling import _radial_ring_sampling


def model(coefficients):
    return GravityModel(
        name="X",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=coefficients,
    )


def run(m, lat, lon, h, **kwargs):
    params = dict(
        ellipsoid=Ellipsoid("S", "Earth", 2 * u.m, 0),
        frame="F",
        epoch=Epoch(2451545, scale="tt"),
        tide_system="zero-tide",
        mask=np.zeros((len(lat), len(lon)), bool),
        block_size=len(lon),
    )
    return list(
        _radial_ring_sampling(m, lat * u.deg, lon * u.deg, h, **(params | kwargs))
    )


def test_monopole_two_radii():
    m = model(Harmonics([1], [0]))
    for (ids, d, dd), radius in zip(run(m, [-90, 35], [17, 197], [0, 2] * u.m), [2, 4]):
        np.testing.assert_allclose(
            d.m_as(u.m / u.s**2), -4 / radius**2, atol=2e-15, rtol=0
        )
        np.testing.assert_allclose(dd.m_as(u.s**-2), 8 / radius**3, atol=2e-15, rtol=0)
        assert len(ids) == 2


def test_coarse_shifted_longitudes_poles_and_seam():
    c = 0.07
    s = -0.02
    m = model(Harmonics([1, 0, 0, 0, 0, c], [0, 0, 0, 0, 0, s]))
    lat = [-90, 32, 90]
    lon = [23, 203, 383]
    # Fully normalised P22(sin psi) = sqrt(15)/2*cos(psi)^2.
    # Degree zero and degree two differentiated analytically.
    for i, (ids, d, dd) in enumerate(run(m, lat, lon, 1 * u.m)):
        r = 3
        phi = np.deg2rad(lat[i])
        lam = np.deg2rad(lon)
        a = (
            np.sqrt(15)
            / 2
            * np.cos(phi) ** 2
            * (c * np.cos(2 * lam) + s * np.sin(2 * lam))
        )
        d_expected = -4 / r**2 * (1 + 3 * (2 / r) ** 2 * a)
        dd_expected = 4 / r**3 * (2 + 12 * (2 / r) ** 2 * a)
        np.testing.assert_allclose(d.m_as(u.m / u.s**2), d_expected, rtol=0, atol=3e-15)
        np.testing.assert_allclose(dd.m_as(u.s**-2), dd_expected, rtol=0, atol=3e-15)
        assert d[0] == d[-1] and dd[0] == dd[-1]
        np.testing.assert_array_equal(ids, np.arange(i * 3, i * 3 + 3))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"frame": "G"},
        {"tide_system": None},
        {"epoch": "unknown"},
        {"mask": [[False, True]]},
        {"block_size": 1},
    ],
)
def test_invalid_conventions(kwargs):
    with pytest.raises(ValueError):
        run(model(Harmonics([1], [0])), [0], [0, 180], 0 * u.m, **kwargs)


def test_unsupported_geometry():
    m = model(Harmonics([1], [0]))
    with pytest.raises(ValueError):
        run(m, [0], [0, 110, 240], 0 * u.m)
    with pytest.raises(ValueError):
        run(m, [0], [0, 180], [[0, 1]] * u.m)


def test_oblate_normal_is_not_radial():
    # At nonzero geodetic latitude on an oblate ellipsoid, the normal
    # and radial directions differ. The monopole radial derivative is
    # always -GM/r², without projection onto the normal.
    a, f, phi, h = 2, 0.25, np.deg2rad(45), 1
    e2 = f * (2 - f)
    n = a / np.sqrt(1 - e2 * np.sin(phi) ** 2)
    rho = (n + h) * np.cos(phi)
    z = (n * (1 - e2) + h) * np.sin(phi)
    r = np.hypot(rho, z)
    _, d, dd = run(
        model(Harmonics([1], [0])),
        [45],
        [17, 197],
        h * u.m,
        ellipsoid=Ellipsoid("oblate", "Earth", a * u.m, f),
    )[0]
    np.testing.assert_allclose(d.m_as(u.m / u.s**2), -4 / r**2, atol=2e-15, rtol=0)
    np.testing.assert_allclose(dd.m_as(u.s**-2), 8 / r**3, atol=2e-15, rtol=0)
    normal = -4 / r**2 * np.cos(phi - np.arctan2(z, rho))
    assert abs(d[0].magnitude - normal) > 1e-3
