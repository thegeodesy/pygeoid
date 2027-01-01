import numpy as np
import pytest
from thegeodesy import u

from pygeoid.estimation._basin_responses import _basin_responses


def test_changing_support():
    rows = [
        ("one", [1, 2, 3] * u.mm, [False, False, False]),
        ("two", [1, 2, np.nan] * u.mm, [False, False, True]),
        ("inadequate", [1, np.nan, np.nan] * u.mm, [False, True, True]),
        ("missing", None, None),
    ]
    # Area*fraction weights 1:2:1; shared and cancelling signed modes.
    modes = {
        "one": {"shared": [1, 2, 3] * u.mm, "cancel": [2, -1, 0] * u.mm},
        "two": {"shared": [-1, -2, np.nan] * u.mm, "cancel": [2, -1, np.nan] * u.mm},
        "inadequate": {
            "shared": [1, np.nan, np.nan] * u.mm,
            "cancel": [0, np.nan, np.nan] * u.mm,
        },
    }
    kw = dict(
        cell_ids=("a", "b", "c"),
        minimum_coverage=0.5,
        unit=u.mm,
        policy="monthly",
        source_names=("shared", "cancel"),
        modes=modes,
    )
    out = _basin_responses(rows, [2, 2, 2] * u.m**2, [0.5, 1, 0.5], **kw)
    assert out.months == ("one", "two")
    assert out.sources == ("shared", "cancel")
    assert out.monthly["inadequate"][0] is None
    assert out.monthly["inadequate"][1] == 0.25
    assert out.monthly["missing"] is None
    assert out.diagnosis["inadequate"][0] == "insufficient coverage"
    # Hand weights [1/4,2/4,1/4] and [1/3,2/3,0].
    expected = np.array([[2, 0], [-5 / 3, 0]])
    np.testing.assert_allclose(out.responses.m_as(u.mm), expected, rtol=0, atol=1e-15)
    np.testing.assert_allclose(
        out.covariance.m_as(u.mm**2),
        [[4, -10 / 3], [-10 / 3, 25 / 9]],
        rtol=0,
        atol=2e-15,
    )
    assert out.responses.magnitude[0, 1] == out.responses.magnitude[1, 1] == 0
    # Intersection includes inadequate month and is inadequate for all.
    common = _basin_responses(
        rows, [2, 2, 2] * u.m**2, [0.5, 1, 0.5], **(kw | {"policy": "intersection"})
    )
    assert common.months == () and common.covariance.shape == (0, 0)
    # Common support without the inadequate month uses identical shared weights.
    common = _basin_responses(
        rows[:2],
        [2, 2, 2] * u.m**2,
        [0.5, 1, 0.5],
        **(
            kw
            | {"policy": "intersection", "modes": {k: modes[k] for k in ("one", "two")}}
        ),
    )
    np.testing.assert_allclose(
        common.responses.m_as(u.mm), [[5 / 3, 0], [-5 / 3, 0]], rtol=0, atol=1e-15
    )
    assert common.monthly["one"][1] == common.monthly["two"][1] == 0.75
    # Equal area/fraction weights on two-cell intersection.
    equal = _basin_responses(
        rows[:2],
        [1, 1, 1] * u.m**2,
        [1, 1, 1],
        **(
            kw
            | {"policy": "intersection", "modes": {k: modes[k] for k in ("one", "two")}}
        ),
    )
    np.testing.assert_array_equal(equal.responses.m_as(u.mm), [[1.5, 0.5], [-1.5, 0.5]])
    np.testing.assert_array_equal(
        equal.covariance.m_as(u.mm**2), [[2.5, -2], [-2, 2.5]]
    )
    bad = dict(modes)
    bad["one"] = {"shared": [1, 2, 3] * u.mm}
    with pytest.raises(ValueError):
        _basin_responses(
            rows, [2, 2, 2] * u.m**2, [0.5, 1, 0.5], **(kw | {"modes": bad})
        )


def test_invalid_active_response_and_unit_conversion():
    rows = [("one", [1, 2] * u.mm, [False, False])]
    kw = dict(
        cell_ids=("a", "b"),
        minimum_coverage=1,
        unit=u.mm,
        policy="monthly",
        source_names=("x",),
    )
    out = _basin_responses(
        rows, [1, 1] * u.m**2, [1, 1], **kw, modes={"one": {"x": [0.001, -0.001] * u.m}}
    )
    assert out.responses.m_as(u.mm)[0, 0] == 0
    assert out.covariance.m_as(u.mm**2)[0, 0] == 0
    with pytest.raises(ValueError):
        _basin_responses(
            rows,
            [1, 1] * u.m**2,
            [1, 1],
            **kw,
            modes={"one": {"x": [np.nan, 1] * u.mm}},
        )
