"""Ordered point evaluation with physical reference and shared error controls."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from thegeodesy.fields import FieldSites
from thegeodesy.geometry import Ellipsoid, Position, Site, paired_sites
from thegeodesy.gravity import monopole, radial_gravity
from thegeodesy.metrology import Quantity
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch, Interval

from pygeoid import u
from pygeoid.models import GravityModel, evaluate_model


def test_evaluate_at_ordered_repeated_sites():
    epoch = Epoch.from_iso("2017-01-01T00:00:00", scale="utc")
    surface = Ellipsoid("sphere", "test", 6000 * u.km, 0)
    points = paired_sites(
        ["A", "B", "A"],
        [0, 30, 0] * u.deg,
        [90, 120, 90] * u.deg,
        [0, 1, 0] * u.m,
        ellipsoid=surface,
        frame="F",
        epoch=epoch,
    )
    sites = FieldSites({"1": points[0], "2": points[1], "3": points[2]})
    gm = Quantity(3.6e14 * u.m**3 / u.s**2, uncertainty=3.6e6)
    result = radial_gravity(monopole(sites, gm, body="test"))

    model = GravityModel(
        name="monopole",
        body="test",
        gm=gm.nominal,
        radius=6000 * u.km,
        tide_system=None,
        coefficients=Harmonics([1], [0]),
    )
    evaluated = evaluate_model(
        model, [0, 30, 0] * u.deg, [90, 120, 90] * u.deg, sites.radii.nominal
    )
    assert evaluated.model is model
    field = evaluated.harmonics.field
    assert_allclose(
        -field.outward.magnitude, result.inward.values.nominal.magnitude, rtol=2e-15
    )
    assert_allclose(
        field.potential.magnitude, result.potential.values.nominal.magnitude, rtol=2e-15
    )

    assert sites.ids == ("1", "2", "3")
    assert sites.epochs == (epoch, epoch, epoch)
    assert_array_equal(result.potential.ids, sites.ids)
    radii = np.array([6000000, 6000001, 6000000])
    gravity = result.inward.values
    assert_allclose(gravity.nominal.m_as(u.m / u.s**2), 3.6e14 / radii**2, rtol=2e-15)
    assert_allclose(
        result.potential.values.nominal.m_as(u.m**2 / u.s**2),
        3.6e14 / radii,
        rtol=2e-15,
    )
    assert_allclose(
        gravity.covariance(gravity).m_as(u.m**2 / u.s**4),
        np.outer(3.6e6 / radii**2, 3.6e6 / radii**2),
        rtol=4e-15,
    )
    assert (gravity[2] - gravity[0]).uncertainty.std.magnitude == 0
    with pytest.raises(ValueError, match="body"):
        radial_gravity(monopole(sites, gm, body="other"))


def test_position_uncertainty_and_coordinate_epochs():
    t = Epoch(2451545, scale="tt")
    ell = Ellipsoid("sphere", "test", 6e6 * u.m, 0)
    offset = Quantity(0 * u.m, uncertainty=2)

    def site(when):
        p = Position.from_spherical(
            0 * u.rad,
            0 * u.rad,
            offset + 6e6 * u.m,
            ellipsoid=ell,
            frame="frame",
            epoch=when,
        )
        return Site("pier", p)

    points = FieldSites({"early": site(t), "late": site(t + Interval(1))})
    result = radial_gravity(monopole(points, 3.6e14 * u.m**3 / u.s**2, body="test"))
    assert (points.epochs[1] - points.epochs[0]).nanoseconds == 1
    # dV/dr = -g and dg/dr = -2g/r. The same radial error affects both visits.
    assert_allclose(
        result.potential.values.covariance(offset).m_as(u.m**3 / u.s**2),
        [-40, -40],
        rtol=2e-15,
    )
    assert_allclose(
        result.inward.values.covariance(offset).m_as(u.m**2 / u.s**2),
        [-80 / 6e6] * 2,
        rtol=2e-15,
    )
    for bad in ({"a": None}, {}):
        with pytest.raises((TypeError, ValueError)):
            FieldSites(bad)


@pytest.mark.parametrize("sign", [-1, 1])
def test_polar_radial_response_has_no_horizontal_component(sign):
    xyz = Quantity([0, 0, sign * 6000000] * u.m, uncertainty=[1, 1, 2])
    surface = Ellipsoid("sphere", "test", 6000 * u.km, 0)
    position = Position(xyz, surface, "F", Epoch(2451545, scale="tt"))
    sites = FieldSites({"pole": Site("A", position)})
    field = radial_gravity(monopole(sites, 360000 * u.km**3 / u.s**2, body="test"))
    g = field.inward.values[0]

    assert_allclose(g.nominal.m_as(u.m / u.s**2), 10, rtol=2e-15)
    assert_allclose(
        g.covariance(xyz).m_as(u.m**2 / u.s**2), [0, 0, -sign * 80 / 6e6], rtol=2e-15
    )
    other = Site("B", Position(xyz, surface, "other", position.epoch))
    with pytest.raises(ValueError, match="frame"):
        FieldSites({"a": sites.points["pole"], "b": other})
    for gm in (-1 * u.m**3 / u.s**2, 2 * u.m, [1] * u.m**3 / u.s**2):
        with pytest.raises(ValueError):
            radial_gravity(monopole(sites, gm, body="test"))
