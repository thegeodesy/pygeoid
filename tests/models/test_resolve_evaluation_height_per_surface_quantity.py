import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.referencing import Epoch
from thegeodesy.referencing.heights import Height, HeightOffset, VerticalReference

from pygeoid.models._surface_policy import _resolve_evaluation_heights

IDS = ("ocean", "depression", "upland", "no_request", "no_geoid")
ELL = VerticalReference("ellipsoidal", "F ellipsoid", "zero-tide")
GE = VerticalReference("orthometric", "local geoid", "zero-tide")
EPOCH = Epoch(2451545, scale="tt")
REQUEST = (IDS, [0, 10, -1, np.nan, 2] * u.km, ELL, [False] * 3 + [True, False])
PHYSICAL = (IDS, [-20, -10, 100, 8, 3] * u.m, GE, [False] * 5)
GEOID = (
    IDS,
    HeightOffset(GE, ELL, [30, -5, 14, 2, 99] * u.m, "supplied N"),
    [False] * 4 + [True],
)


def resolve(names, **overrides):
    kwargs = dict(
        target=ELL,
        body="Earth",
        frame="F",
        epoch=EPOCH,
        requested=REQUEST,
        physical=PHYSICAL,
        geoid=GEOID,
    )
    return _resolve_evaluation_heights(IDS, names, **(kwargs | overrides))


def check(samples, expected, mask):
    assert samples.ids == IDS
    assert samples.mask == tuple(mask)
    assert samples.values.nominal.units == u.m
    np.testing.assert_allclose(
        samples.values.nominal.m_as(u.m)[~np.array(mask, dtype=bool)],
        expected,
        rtol=0,
        atol=1e-12,
    )


def test_requested_vs_actual_and_separate_masks():
    names = ("gravity_disturbance", "gravity_ell", "gravity_anomaly_cl", "geoid")
    actual = resolve(names)
    assert tuple(r.quantity for r in actual) == names
    assert tuple(r.surface for r in actual) == (
        "physical",
        "requested",
        "geoid",
        "ellipsoid",
    )
    for record in actual:
        assert (record.reference, record.body, record.frame, record.epoch) == (
            ELL,
            "Earth",
            "F",
            EPOCH,
        )
        check(record.requested_height, [0, 10000, -1000, 2000], [0, 0, 0, 1, 0])
    check(actual[0].actual_height, [10, -15, 114, 10], [0, 0, 0, 0, 1])
    check(actual[1].actual_height, [0, 10000, -1000, 2000], [0, 0, 0, 1, 0])
    check(actual[2].actual_height, [30, -5, 14, 2], [0, 0, 0, 0, 1])
    check(actual[3].actual_height, [0] * 5, [0] * 5)


def test_direct_physical_height_and_all_missing_conversion():
    terrain = (IDS, [-3, 0, 1, 2, 3] * u.m, ELL, [False, True, False, False, False])
    (result,) = resolve(("height_anomaly",), physical=terrain)
    check(result.actual_height, [-3, 1, 2, 3], [0, 1, 0, 0, 0])
    (result,) = resolve(("gravity_anomaly_cl",), geoid=(IDS, GEOID[1], [True] * 5))
    check(result.actual_height, [], [1] * 5)


@pytest.mark.parametrize(
    "name",
    ["gravity_earth", "gravity_disturbance", "gravity_anomaly", "height_anomaly"],
)
def test_surface_quantities(name):
    (result,) = resolve((name,))
    check(result.actual_height, [10, -15, 114, 10], [0, 0, 0, 0, 1])


@pytest.mark.parametrize(
    "name",
    [
        "gravity_ell",
        "gravitation_ell",
        "gravitation",
        "potential_ell",
        "height_anomaly_ell",
        "gravity_disturbance_sa",
        "gravity_anomaly_sa",
        "second_r_derivative",
    ],
)
def test_requested_quantities(name):
    (result,) = resolve((name,), physical=None, geoid=None)
    check(result.actual_height, [0, 10000, -1000, 2000], [0, 0, 0, 1, 0])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"body": "Moon"},
        {"epoch": None},
        {"frame": ""},
        {"physical": None},
        {"geoid": None},
        {"requested": (IDS[::-1], REQUEST[1], ELL, REQUEST[3])},
        {"requested": (IDS, REQUEST[1], GE, REQUEST[3])},
        {"physical": (IDS, PHYSICAL[1], GE, [False] * 4)},
        {
            "physical": (
                IDS,
                PHYSICAL[1],
                VerticalReference("orthometric", "wrong", "zero-tide"),
                [False] * 5,
            )
        },
        {"geoid": (IDS[::-1], GEOID[1], GEOID[2])},
        {"requested": (IDS, [0, 1, 2, np.nan, 4] * u.m, ELL, [False] * 5)},
    ],
)
def test_invalid_declarations(kwargs):
    with pytest.raises(ValueError):
        resolve(("gravity_earth",), **kwargs)


def test_unsupported_and_duplicate_quantity():
    with pytest.raises(ValueError):
        resolve(("unknown",))
    with pytest.raises(ValueError):
        resolve(("gravity_ell", "gravity_ell"))


def test_scalar_height_and_physical_gap_independent_of_geoid():
    terrain = (
        IDS,
        [-20, np.nan, 100, 8, 3] * u.m,
        GE,
        [False, True, False, False, False],
    )
    physical, geoid, ell = resolve(
        ("gravity_earth", "gravity_anomaly_cl", "gravity_ell"),
        requested=Height(2 * u.cm, ELL),
        physical=terrain,
    )
    check(physical.actual_height, [10, 114, 10], [0, 1, 0, 0, 1])
    check(geoid.actual_height, [30, -5, 14, 2], [0, 0, 0, 0, 1])
    check(ell.actual_height, [0.02] * 5, [0] * 5)
