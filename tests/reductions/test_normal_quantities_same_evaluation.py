import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.fields import FieldSites
from thegeodesy.geometry import Ellipsoid, Position, Site
from thegeodesy.gravity import GRS80, LevelEllipsoid
from thegeodesy.metrology import Quantity
from thegeodesy.referencing import Epoch

from pygeoid.reductions._normal import _normal_quantities

POT = u.m**2 / u.s**2
ACC = u.m / u.s**2


def _sites(field, rows):
    return FieldSites(
        {
            key: Site(
                key,
                Position.from_geodetic(
                    lat * u.deg,
                    lon * u.deg,
                    h * u.m,
                    ellipsoid=field.surface,
                    frame="body-fixed",
                    epoch=Epoch(2451545, scale="tt"),
                ),
            )
            for key, lat, lon, h in rows
        }
    )


def test_surface_and_height_derivative():
    sites = _sites(
        GRS80,
        [
            ("east", 0, 44, 0),
            ("north", 90, 0, 0),
            ("south", -57, -23, 0),
            ("above", 0, 44, 1010),
            ("middle", 0, 44, 1000),
            ("below", 0, 44, 990),
        ],
    )
    r = _normal_quantities(sites, field=GRS80, frame="body-fixed")
    assert r.sites is sites and r.field is GRS80
    assert r.potential.ids == r.gravity.ids == sites.ids
    p = r.potential.values.nominal.m_as(POT)
    a = r.gravity.values.nominal.m_as(ACC)
    # Moritz GRS80 defining constant, independent of site latitude.
    np.testing.assert_allclose(p[:3], 62636860.85004612, atol=1e-6, rtol=0)
    # At the equator the gradient points inward along the ellipsoidal
    # normal, so its magnitude equals the negative height derivative.
    assert abs(-(p[3] - p[5]) / 20 - a[4]) < 2e-9
    assert p[3] < p[4] < p[5] < p[0]


def test_explicit_nonearth_sphere_and_errors():
    field = LevelEllipsoid(
        Ellipsoid("sphere", "synthetic", 1000 * u.km, 0),
        1e13 * u.m**3 / u.s**2,
        0 * u.rad / u.s,
    )
    sites = _sites(field, [("far", -23, 77, 1e6), ("near", 90, 88, 0)])
    r = _normal_quantities(sites, field=field, frame="body-fixed")
    # Exact nonrotating sphere: U=GM/r and gamma=GM/r^2.
    np.testing.assert_allclose(
        r.potential.values.nominal.m_as(POT), [5e6, 1e7], atol=1e-8, rtol=0
    )
    np.testing.assert_allclose(
        r.gravity.values.nominal.m_as(ACC), [2.5, 10], atol=1e-14, rtol=0
    )
    with pytest.raises(ValueError, match="frame"):
        _normal_quantities(sites, field=field, frame="other")
    with pytest.raises(ValueError, match="surface"):
        _normal_quantities(sites, field=GRS80, frame="body-fixed")
    p = Position(
        Quantity([1e6, 0, 0] * u.m, uncertainty=[1, 0, 0]),
        field.surface,
        "body-fixed",
        Epoch(2451545, scale="tt"),
    )
    with pytest.raises(NotImplementedError, match="uncertainty"):
        _normal_quantities(
            FieldSites({"uncertain": Site("uncertain", p)}),
            field=field,
            frame="body-fixed",
        )
