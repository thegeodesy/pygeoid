import math

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch

from pygeoid.models import GravityModel
from pygeoid.models._body_field import _body_field


@pytest.mark.parametrize(
    "body,a,gm,f",
    [
        ("One", 2.0, 4.0, 0.0),
        ("Two", 3.0, 27.0, 0.0),
        ("Flat", 4.0, 16.0, 0.2),
    ],
)
def test_observables(body, a, gm, f):
    # Reference radius inside polar surface; evaluation is geodetic.
    m = GravityModel(
        name="test",
        body=body,
        frame="F",
        tide_system=None,
        gm=gm * u.m**3 / u.s**2,
        radius=(a * (1 - f)) * u.m,
        coefficients=Harmonics([1], [0]),
    )
    requested = (
        "gravitational_potential",
        "centrifugal_potential",
        "total_gravity",
        "radial_inward",
    )
    kw = dict(
        block_size=2,
        observables=requested,
        ids=["oblique", "pole"],
        latitude=[30, 90] * u.deg,
        longitude=[45, 0] * u.deg,
        vertical=[1, 0] * u.m,
        latitude_kind="geodetic",
        longitude_direction="east",
        ellipsoid=Ellipsoid("E", body, a * u.m, f),
        frame="F",
        epoch=Epoch(2451545, scale="tt"),
        spin=-0.1 * u.rad / u.s,
    )
    sites, spin, speed, gravity, obs = _body_field(m, **kw)
    assert spin.m_as(u.rad / u.s) == -0.1 and speed.m_as(u.rad / u.s) == 0.1
    assert tuple(obs) == requested
    for row in obs.values():
        assert row.ids == sites.ids
    expected = {key: [] for key in requested}
    for phi, h in ((math.radians(30), 1), (math.pi / 2, 0)):
        # Independent geodetic-to-Cartesian formula and central field.
        eccentricity2 = f * (2 - f)
        prime = a / math.sqrt(1 - eccentricity2 * math.sin(phi) ** 2)
        rho = (prime + h) * math.cos(phi)
        z = ((1 - eccentricity2) * prime + h) * math.sin(phi)
        r = math.hypot(rho, z)
        radial_g = -gm / r**3
        horizontal = (radial_g + 0.01) * rho
        vertical = radial_g * z
        expected["gravitational_potential"].append(gm / r)
        expected["centrifugal_potential"].append(0.005 * rho**2)
        expected["total_gravity"].append(math.hypot(horizontal, vertical))
        expected["radial_inward"].append(-(horizontal * rho + vertical * z) / r)
    for key in requested:
        unit = u.m**2 / u.s**2 if key.endswith("potential") else u.m / u.s**2
        np.testing.assert_allclose(
            obs[key].values.nominal.m_as(unit), expected[key], atol=2e-14, rtol=0
        )
    assert obs["centrifugal_potential"].values.nominal.magnitude[-1] == 0
    _, _, _, _, reverse = _body_field(
        m, **(kw | dict(longitude_direction="west", spin=0.1 * u.rad / u.s))
    )
    for key in requested:
        np.testing.assert_allclose(
            reverse[key].values.nominal.magnitude,
            obs[key].values.nominal.magnitude,
            atol=2e-14,
            rtol=0,
        )
    assert len(_body_field(m, **(kw | {"observables": ()}))) == 4
    with pytest.raises(ValueError):
        _body_field(m, **(kw | {"observables": ("unknown",)}))


def test_longitude_reversal_non_axisymmetric():
    m = GravityModel(
        name="test",
        body="Other",
        frame="F",
        tide_system=None,
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics([1, 0, 0], [0, 0, 0.25]),
    )
    kw = dict(
        block_size=1,
        observables=("gravitational_potential", "centrifugal_potential"),
        ids=["equator"],
        latitude=[0] * u.deg,
        longitude=[30] * u.deg,
        vertical=[3] * u.m,
        latitude_kind="planetocentric",
        ellipsoid=Ellipsoid("S", "Other", 2 * u.m, 0),
        frame="F",
        epoch=Epoch(2451545, scale="tt"),
        spin=0.1 * u.rad / u.s,
    )
    for direction, sign in (("east", 1), ("west", -1)):
        *_, obs = _body_field(m, **kw, longitude_direction=direction)
        v = 4 / 3 * (1 + sign * 2 / 3 * math.sqrt(3) * 0.25 * 0.5)
        assert obs["gravitational_potential"].values.nominal.m_as(u.m**2 / u.s**2)[
            0
        ] == pytest.approx(v, abs=2e-14, rel=0)
        assert obs["centrifugal_potential"].values.nominal.m_as(u.m**2 / u.s**2)[
            0
        ] == pytest.approx(0.045, abs=2e-14, rel=0)
