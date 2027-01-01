import math

import numpy as np
import pytest
from thegeodesy.fields import FieldSites
from thegeodesy.geometry import Ellipsoid, paired_sites
from thegeodesy.referencing import Epoch

from pygeoid import u
from pygeoid.models._plumb_angles import _labelled_plumb_angles


def test_labelled_deflections():
    ids = ("pole", "tiny", "oblique", "reversed", "masked")
    sites = FieldSites(
        dict(
            zip(
                ids,
                paired_sites(
                    ids,
                    [90, 0, 35, 0, 0] * u.deg,
                    [30, 0, 25, 0, 0] * u.deg,
                    [0] * 5 * u.m,
                    ellipsoid=Ellipsoid("E", "Earth", 6371 * u.km, 0.003),
                    frame="F",
                    epoch=Epoch(2451545, scale="tt"),
                ),
                strict=True,
            )
        )
    )
    vectors = [[-3, 0, 4], [0, 1e-12, 1], [-3, 4, 12], [0, 0, -1], [0, 0, 0]]
    rows = [
        (key, key == "masked", None, None, np.array(v) * u.m / u.s**2)
        for key, v in zip(ids, vectors, strict=True)
    ]
    kw = dict(
        pole_longitudes={"pole": 30 * u.deg}, convention="finite", angular_unit=u.rad
    )
    result = _labelled_plumb_angles(rows, sites, **kw)
    assert [x.id for x in result] == list(ids)
    assert result[0].frame.pole_longitude.m_as(u.deg) == pytest.approx(30)
    assert result[0].angles.north.m_as(u.rad) == pytest.approx(
        math.atan(3 / 4), abs=2e-15, rel=0
    )
    np.testing.assert_allclose(result[0].angles.up, [0.6, 0, -0.8], atol=2e-15)
    assert result[1].angles.east.m_as(u.rad) == pytest.approx(-1e-12, abs=1e-26, rel=0)
    oblique = result[2]
    phi, lon = math.radians(35), math.radians(25)
    north = np.array(
        [-math.sin(phi) * math.cos(lon), -math.sin(phi) * math.sin(lon), math.cos(phi)]
    )
    east = np.array([-math.sin(lon), math.cos(lon), 0])
    up = np.array(
        [math.cos(phi) * math.cos(lon), math.cos(phi) * math.sin(lon), math.sin(phi)]
    )
    xyz = (3 * north - 4 * east + 12 * up) / 13
    np.testing.assert_allclose(
        oblique.frame.matrix.T @ oblique.angles.up, xyz, atol=2e-15
    )
    assert oblique.angles.total.m_as(u.rad) == pytest.approx(
        math.acos(12 / 13), abs=2e-15, rel=0
    )
    assert not result[3].missing and result[3].angles is None
    assert result[4].missing and result[4].angles is None
    linear = _labelled_plumb_angles(
        rows, sites, **(kw | dict(convention="linear", angular_unit=u.arcsecond))
    )
    factor = 180 * 3600 / math.pi
    assert linear[2].angles.north.m_as(u.arcsecond) == pytest.approx(
        factor * 3 / 12, abs=1e-9, rel=0
    )
    assert linear[2].angles.east.m_as(u.arcsecond) == pytest.approx(
        -factor * 4 / 12, abs=1e-9, rel=0
    )
    assert linear[2].angles.total.m_as(u.arcsecond) == pytest.approx(
        factor * 5 / 12, abs=1e-9, rel=0
    )
    for change in (
        dict(pole_longitudes={}),
        dict(angular_unit=u.deg),
        dict(convention="unknown"),
    ):
        with pytest.raises(ValueError):
            _labelled_plumb_angles(rows, sites, **(kw | change))
    with pytest.raises(ValueError):
        _labelled_plumb_angles(rows[::-1], sites, **kw)
