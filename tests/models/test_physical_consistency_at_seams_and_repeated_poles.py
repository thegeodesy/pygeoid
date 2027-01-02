"""Nominal duplicate grid checks at common Cartesian positions."""

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.metrology import Quantity
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch

from pygeoid.models import GlobalGravityModel
from pygeoid.models._grid_consistency import _grid_consistency


def case(height=None, mask=None):
    m = GlobalGravityModel(
        name="synthetic",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics([1, 0.03, 0.02], [0, 0, -0.04]),
    )
    # An order-one term has nonzero horizontal acceleration at BOTH poles.
    y = np.array([90, 35, -90])
    x = np.array([0.1, 120.0, 240.0, 360.1])
    shape = (3, 4)
    if height is None:
        height = np.ones(shape)
    if mask is None:
        mask = np.zeros(shape, bool)
    return m.evaluate_grid(
        y * u.deg,
        x * u.deg,
        height * u.m,
        ellipsoid=Ellipsoid("E", "Earth", 2 * u.m, 0.1),
        frame="F",
        epoch=Epoch(2451545, scale="tt"),
        tide_system="zero-tide",
        mask=mask,
        omega=0.2 * u.rad / u.s,
    )


TOL = dict(
    potential_atol=2e-14 * u.m**2 / u.s**2, acceleration_atol=3e-14 * u.m / u.s**2
)


def altered(grid, name, index, increment, component=None):
    channel = getattr(grid, name)
    sample = channel if component is None else channel[component]
    q = sample.values.nominal
    data = q.magnitude.copy()
    data[index] += increment
    updated = sample._replace(values=Quantity.exact(data * q.units))
    if component is not None:
        channel = list(channel)
        channel[component] = updated
        updated = tuple(channel)
    return grid._replace(**{name: updated})


def test_two_poles_fractional_seam_and_cartesian_comparison():
    g = case()
    r = _grid_consistency(g, **TOL)
    assert [x.ids for x in r.groups] == [
        ("0", "1", "2", "3"),
        ("4", "7"),
        ("8", "9", "10", "11"),
    ]
    assert all(x.ids == x.active_ids for x in r.groups)
    # The raw local north/east components at a pole are NOT equal.
    ned = np.stack([x.nominal.magnitude for x in g.gravitational_acceleration], axis=-1)
    assert np.ptp(ned[0, :, 0]) > 0.01 and np.ptp(ned[2, :, 1]) > 0.01
    assert r.maximum["gravitational_potential"].m_as(u.m**2 / u.s**2) < 2e-14
    for key in (
        "gravitational_acceleration",
        "centrifugal_acceleration",
        "total_acceleration",
    ):
        assert r.maximum[key].m_as(u.m / u.s**2) < 3e-14
    # Independent analytic Cartesian field at both poles, using
    # V=GM/r + GM*R*sqrt(3)*a.p/r^3 and its derivative.
    a = np.array([0.02, -0.04, 0.03])
    rpolar = 2 * (1 - 0.1) + 1
    for row, sign in [(0, 1), (2, -1)]:
        pos = np.array([0, 0, sign * rpolar])
        dot = a @ pos
        expected = -4 * pos / rpolar**3 + 8 * np.sqrt(3) * (
            a / rpolar**3 - 3 * dot * pos / rpolar**5
        )
        phi = sign * np.pi / 2
        for col, lon in enumerate(g.longitude.m_as(u.rad)):
            n = np.array(
                [-np.sin(phi) * np.cos(lon), -np.sin(phi) * np.sin(lon), np.cos(phi)]
            )
            e = np.array([-np.sin(lon), np.cos(lon), 0])
            d = -np.array(
                [np.cos(phi) * np.cos(lon), np.cos(phi) * np.sin(lon), np.sin(phi)]
            )
            np.testing.assert_allclose(
                np.stack([n, e, d]).T @ ned[row, col], expected, atol=3e-14, rtol=0
            )


@pytest.mark.parametrize(
    "channel,component",
    [
        ("gravitational_potential", None),
        ("gravitational_acceleration", 0),
        ("centrifugal_acceleration", 1),
        ("total_acceleration", 2),
    ],
)
def test_conflicting_same_channel_rejected(channel, component):
    g = case()
    g = altered(g, channel, 2, 0.01, component)
    with pytest.raises(ValueError, match=channel):
        _grid_consistency(g, **TOL)


def test_distinct_heights_and_masked_omissions():
    height = np.ones((3, 4))
    height[0, 1] = 2
    height[1, 3] = 3
    mask = np.zeros((3, 4), bool)
    mask[0, 2] = True
    mask[2] = True
    g = case(height, mask)
    for index in (1, 2, 7, 8, 9):
        g = altered(g, "gravitational_potential", index, 100)
    r = _grid_consistency(g, **TOL)
    assert [x.ids for x in r.groups] == [("0", "2", "3"), ("8", "9", "10", "11")]
    assert r.groups[0].active_ids == ("0", "3")
    assert r.groups[1].active_ids == ()
    assert all(v is None for v in r.groups[1].spreads.values())


def test_pairwise_range_not_anchor_only_and_bad_tolerance():
    g = case()
    # Each altered scalar is inside tolerance of anchor but not each other.
    g = altered(g, "gravitational_potential", 1, 0.75)
    g = altered(g, "gravitational_potential", 2, -0.75)
    with pytest.raises(ValueError, match="gravitational_potential"):
        _grid_consistency(g, **(TOL | {"potential_atol": 1 * u.m**2 / u.s**2}))
    for value in (-1, np.nan, np.inf):
        with pytest.raises(ValueError, match="tolerance"):
            _grid_consistency(
                case(), **(TOL | {"acceleration_atol": value * u.m / u.s**2})
            )


def test_near_seam_and_near_pole_are_not_duplicates():
    g = case()
    # Explicitly unequal coordinate labels must not be merged by a
    # tolerance intended only for physical channel comparisons.
    g = g.model.evaluate_grid(
        [89.999999, 35] * u.deg,
        [0.1, 360.100000001] * u.deg,
        1 * u.m,
        ellipsoid=g.ellipsoid,
        frame=g.frame,
        epoch=g.epoch,
        tide_system=g.tide_system,
        mask=[[False, False], [False, False]],
    )
    g = altered(g, "gravitational_potential", 1, 100)
    g = altered(g, "gravitational_potential", 3, 100)
    result = _grid_consistency(g, **TOL)
    assert result.groups == ()
    assert all(v is None for v in result.maximum.values())
    # Equal latitude, meridian and height across different rows are also
    # duplicates, not just the repeated columns of one latitude ring.
    repeat = g.model.evaluate_grid(
        [35, 35] * u.deg,
        [0.1] * u.deg,
        1 * u.m,
        ellipsoid=g.ellipsoid,
        frame=g.frame,
        epoch=g.epoch,
        tide_system=g.tide_system,
        mask=[[False], [False]],
    )
    assert _grid_consistency(repeat, **TOL).groups[0].ids == ("0", "1")
