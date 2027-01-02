import numpy as np
import pytest
from thegeodesy import u

from pygeoid.models._water_contrast import _water_contrast


def convention():
    return dict(
        body="Earth",
        frame="CE",
        tide_system="zero-tide",
        normalisation="4pi",
        radius=2 * u.m,
        mean_density=3 * u.kg / u.m**3,
        density=1 * u.kg / u.m**3,
        density_identity="water",
        k_prime=[0, 0, -0.5, -1],
        degree_zero="exclude",
        degree_one="exclude",
        grid_identity="cells",
    )


def pair(left, right, **changes):
    kw = dict(
        left_convention=convention(),
        right_convention=convention(),
        left_observed=[False, False, True, False],
        right_observed=[False, False, True, False],
    )
    return _water_contrast(left, right, **(kw | changes))


def fields():
    ids = ("a", "b", "c", "d")
    return (
        ("ref", ids, [4, 6, np.nan, 3] * u.m, [False, False, True, False]),
        ("ref", ids, [1000, np.nan, 7000, 3000] * u.mm, [False, True, False, False]),
    )


def test_signed_contrast_common_cells_and_missing_degree():
    a, b = fields()
    r = pair(a, b)
    assert r.ids == a[1] and r.reference_identity == "ref"
    np.testing.assert_array_equal(r.values.m_as(u.m), [3, np.nan, np.nan, 0])
    np.testing.assert_array_equal(r.mask, [False, True, True, False])
    assert r.observed_degrees == (False, False, True, False)
    assert r.convention.density_identity == "water"
    assert r.convention.k_prime == (0, 0, -0.5, -1)
    assert r.excluded_degrees == (0, 1) and r.missing_degrees == (3,)
    np.testing.assert_array_equal(pair(b, a).values.m_as(u.m), [-3, np.nan, np.nan, 0])
    b_masked = b[:3] + ([True] * 4,)
    assert pair(a, b_masked).mask.all()
    assert np.isnan(pair(a, b_masked).values.magnitude).all()
    assert not r.mask.flags.writeable
    assert np.isnan(a[2].magnitude[2])


@pytest.mark.parametrize(
    "change",
    [
        {"density_identity": "other water"},
        {"density": 2 * u.kg / u.m**3},
        {"mean_density": 4 * u.kg / u.m**3},
        {"k_prime": [0, 0, -0.6, -1]},
        {"grid_identity": "other cells"},
        {"radius": 3 * u.m},
        {"frame": "CM"},
        {"tide_system": "mean-tide"},
    ],
)
def test_changed_convention_is_rejected(change):
    a, b = fields()
    with pytest.raises(ValueError, match="conventions differ"):
        pair(a, b, right_convention=convention() | change)


def test_unequal_support_and_invalid_cells_are_rejected():
    a, b = fields()
    with pytest.raises(ValueError, match="Unequal"):
        pair(a, b, right_observed=[False, False, False, False])
    with pytest.raises(ValueError, match="IDs"):
        pair(a, b[:1] + (("b", "a", "c", "d"),) + b[2:])
    with pytest.raises(ValueError, match="Invalid"):
        pair(a, b[:3] + ([False] * 4,))
    with pytest.raises(ValueError, match="reference"):
        pair(a, ("different",) + b[1:])
    with pytest.raises(ValueError, match="Singular"):
        pair(
            a,
            b,
            left_observed=[False, False, True, True],
            right_observed=[False, False, True, True],
        )

    with pytest.raises(ValueError, match="No observed"):
        pair(a, b, left_observed=[False] * 4, right_observed=[False] * 4)


def test_included_degree_one_requires_observed_support():
    config = convention() | {"degree_one": "include"}
    with pytest.raises(ValueError, match="degree one"):
        pair(*fields(), left_convention=config, right_convention=config)
