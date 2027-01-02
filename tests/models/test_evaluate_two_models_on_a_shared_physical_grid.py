from dataclasses import replace

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.metrology import Quantity, Source
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch

from pygeoid.models import GlobalGravityModel, ModelSource
from pygeoid.models._grid_difference import _grid_difference

POT = u.m**2 / u.s**2
ACC = u.m / u.s**2


@pytest.fixture
def setup():
    left = GlobalGravityModel(
        name="left",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=6 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics([1, 0.125, 0], [0, 0, 0]),
        source=ModelSource("left source", "1" * 64),
    )
    right = GlobalGravityModel(
        name="right",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4 * u.m**3 / u.s**2,
        radius=3 * u.m,
        coefficients=Harmonics([1], [0]),
        source=ModelSource("right source", "2" * 64),
    )
    source = Source("common spin", True)
    omega = Quantity.from_responses(0.1 * u.rad / u.s, {source: [[0.01]]})
    opts = dict(
        latitude=[30, -30] * u.deg,
        longitude=[0, 180, 360] * u.deg,
        height=np.array([[0, 0.25, 0], [1, 1.5, 1]]) * u.m,
        ellipsoid=Ellipsoid("sphere", "Earth", 3 * u.m, 0),
        frame="F",
        epoch=Epoch(2451545, scale="tt"),
        tide_system="zero-tide",
        omega=omega,
        mask=np.zeros((2, 3), bool),
    )
    return left, right, opts, source


def test_signed_grid_and_union_mask_with_shared_rotation(setup):
    left, right, opts, source = setup
    a = left.evaluate_grid(
        **(
            opts
            | {"mask": [[False, True, False], [False, False, False]], "block_size": 2}
        )
    )
    b = right.evaluate_grid(
        **(
            opts
            | {"mask": [[False, False, False], [False, False, True]], "block_size": 4}
        )
    )
    d = _grid_difference(a, b)
    assert d.left is a and d.right is b
    assert d.axes == ("latitude", "longitude") and d.components == (
        "north",
        "east",
        "down",
    )
    np.testing.assert_array_equal(d.ids, [["0", "1", "2"], ["3", "4", "5"]])
    np.testing.assert_array_equal(d.mask, [[False, True, False], [False, False, True]])
    assert not d.mask.flags.writeable
    assert d.degree_ranges == ((0, 1), (0, 0))
    assert d.sources == (left.source, right.source)
    assert d.spins == (a.omega, b.omega)

    # Independent monopole + normalised zonal dipole on a sphere:
    # V_L-V_R = 2/r + A sin(phi)/r², A=6*2*sqrt(3)/8.
    # North acceleration = (1/r)dV/dphi, down = -dV/dr.
    r = 3 + opts["height"].m_as(u.m)
    phi = np.deg2rad(np.array([30, -30])[:, None])
    amp = 6 * 2 * np.sqrt(3) / 8
    expected_v = 2 / r + amp * np.sin(phi) / r**2
    expected = (
        amp * np.cos(phi) / r**3,
        np.zeros_like(r),
        2 / r**2 + 2 * amp * np.sin(phi) / r**3,
    )
    np.testing.assert_allclose(
        d.gravitational_potential.nominal.m_as(POT), expected_v, atol=3e-14, rtol=0
    )
    for g, t, centrifugal, truth in zip(
        d.gravitational_acceleration,
        d.total_acceleration,
        d.centrifugal_acceleration,
        expected,
        strict=True,
    ):
        np.testing.assert_allclose(g.nominal.m_as(ACC), truth, atol=3e-14, rtol=0)
        np.testing.assert_allclose(t.nominal.m_as(ACC), truth, atol=3e-14, rtol=0)
        np.testing.assert_array_equal(centrifugal.nominal.m_as(ACC), 0)
        # Shared spin uncertainty cancels; do not treat the two evaluated
        # centrifugal fields as independent measurements.
        np.testing.assert_array_equal(t.values.responses[source].toarray(), 0)
        np.testing.assert_array_equal(centrifugal.values.responses[source].toarray(), 0)
    reverse = _grid_difference(b, a)
    np.testing.assert_array_equal(reverse.mask, d.mask)
    np.testing.assert_array_equal(
        reverse.gravitational_potential.nominal.magnitude,
        -d.gravitational_potential.nominal.magnitude,
    )

    # Same nominal spin but distinct source responses remain independent.
    other = Source("another spin", True)
    c = right.evaluate_grid(
        **(
            opts
            | {"omega": Quantity.from_responses(0.1 * u.rad / u.s, {other: [[0.01]]})}
        )
    )
    unequal = _grid_difference(a, c)
    down = unequal.centrifugal_acceleration[2].values
    # Centrifugal down = -omega² r cos²(phi), derivative -2 omega r cos²(phi).
    response = (-2 * 0.1 * 0.01 * r * np.cos(phi) ** 2).ravel()
    np.testing.assert_allclose(
        down.responses[source].toarray()[:, 0], response, atol=3e-14, rtol=0
    )
    np.testing.assert_allclose(
        down.responses[other].toarray()[:, 0], -response, atol=3e-14, rtol=0
    )


def test_same_shape_shifted_or_different_convention_rejected(setup):
    left, right, opts, _ = setup
    a = left.evaluate_grid(**opts)
    for change in (
        {"longitude": [1e-12, 180, 360] * u.deg},
        {"latitude": [-30, 30] * u.deg},
        {"height": opts["height"] + 1e-12 * u.m},
        {"epoch": Epoch(2451546, scale="tt")},
        {"ellipsoid": Ellipsoid("other sphere", "Earth", 3.1 * u.m, 0)},
        {"omega": 0.2 * u.rad / u.s},
        {"omega": None},
    ):
        b = right.evaluate_grid(**(opts | change))
        np.testing.assert_array_equal(a.ids, b.ids)
        with pytest.raises(ValueError):
            _grid_difference(a, b)
    for attr, value in (("frame", "other"), ("tide_system", "mean-tide")):
        changed = replace(right, **{attr: value})
        b = changed.evaluate_grid(**(opts | {attr: value}))
        with pytest.raises(ValueError):
            _grid_difference(a, b)
    b = right.evaluate_grid(**opts)
    with pytest.raises(ValueError, match="dimensions"):
        _grid_difference(
            a,
            b._replace(
                gravitational_potential=b.gravitational_potential._replace(shape=(3, 2))
            ),
        )


def test_distinct_effective_lower_degree_and_omitted_rotation(setup):
    left, right, opts, _ = setup
    opts |= {"omega": None}
    a = left.select(min_degree=1).evaluate_grid(**opts)
    b = right.evaluate_grid(**opts)
    d = _grid_difference(a, b)
    assert d.degree_ranges == ((1, 1), (0, 0))
    assert d.spins == (None, None)
    r = 3 + opts["height"].magnitude
    phi = np.deg2rad(np.array([30, -30])[:, None])
    expected = 6 * 2 * np.sqrt(3) / 8 * np.sin(phi) / r**2 - 4 / r
    np.testing.assert_allclose(
        d.gravitational_potential.nominal.m_as(POT), expected, atol=3e-14, rtol=0
    )
    explicit = right.evaluate_grid(**(opts | {"omega": 0 * u.rad / u.s}))
    with pytest.raises(ValueError, match="spin"):
        _grid_difference(a, explicit)
