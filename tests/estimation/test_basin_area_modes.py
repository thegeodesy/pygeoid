import numpy as np
import pytest
from thegeodesy import u

from pygeoid.estimation._basin_area_modes import _basin_area_modes
from pygeoid.models._basin_mean import _basin_mean


def test_signed_modes_and_nominal_coverage():
    rows = [
        ("full", [1, 4, 7] * u.mm, [False, False, False]),
        ("threshold", [7, 4, np.nan] * u.mm, [False, False, True]),
        ("constant", [5, 5, 5] * u.mm, [False, False, False]),
        ("low", [1, np.nan, np.nan] * u.mm, [False, True, True]),
        ("gap", None, None),
    ]
    areas = [2, 4, 2] * u.m**2
    f = np.array([0.5, 0.5, 0.5])
    d = np.array([0.25, -0.25, 0.25])
    kw = dict(
        cell_ids=("a", "b", "c"),
        minimum_coverage=0.75,
        unit=u.mm,
        policy="monthly",
        modes={"boundary": d, "scale": f / 4},
    )
    result = _basin_area_modes(rows, areas, f, **kw)
    assert result.months == ("full", "threshold", "constant")
    assert result.monthly["threshold"][1] == 0.75
    assert result.monthly["low"][0] is None
    assert result.monthly["gap"] is None
    # Full mean 4; threshold mean 5. On threshold: (0.5*2-1*(-1))/3.
    expected = [[0, 0], [2 / 3, 0], [0, 0]]
    np.testing.assert_allclose(result.responses.m_as(u.mm), expected, atol=1e-15)
    np.testing.assert_allclose(
        result.covariance.m_as(u.mm**2), np.diag([0, 4 / 9, 0]), atol=1e-15
    )
    # Hold the nominal support fixed during a finite difference, irrespective
    # of eligibility changing on one side of the threshold.
    eps = 1e-5
    _, h, mask = rows[1]
    means = [
        _basin_mean(
            h,
            areas,
            f + sign * eps * d,
            mask,
            cell_ids=kw["cell_ids"],
            minimum_coverage=0,
        )[0].m_as(u.mm)
        for sign in (1, -1)
    ]
    assert (means[0] - means[1]) / (2 * eps) == pytest.approx(2 / 3, abs=1e-9)

    common = _basin_area_modes(rows[:2], areas, f, **(kw | {"policy": "intersection"}))
    assert common.months == ("full", "threshold")
    np.testing.assert_allclose(
        common.responses.m_as(u.mm), [[-2 / 3, 0], [2 / 3, 0]], atol=1e-15
    )
    assert common.covariance.m_as(u.mm**2)[0, 1] == pytest.approx(-4 / 9)


def test_fixed_boundary_and_invalid_directions():
    args = (
        [("Jan", [np.nan, 2, 4] * u.mm, [False] * 3)],
        [1, 1, 1] * u.m**2,
        [0, 1, 0.5],
    )
    kw = dict(cell_ids=("a", "b", "c"), minimum_coverage=1, unit=u.mm, policy="monthly")
    out = _basin_area_modes(*args, **kw, modes={"mode": [0, 0, 0.25]})
    assert out.responses.m_as(u.mm)[0, 0] == pytest.approx(2 / 9)
    for bad in ([0.1, 0, 0], [0, -0.1, 0], [0, 0, np.nan], [0, 0], [True] * 3):
        with pytest.raises(ValueError):
            _basin_area_modes(*args, **kw, modes={"mode": bad})


@pytest.mark.parametrize("direction", [{"edge ": [0.1, 0]}, {"edge": [1e-180, 0]}])
def test_ambiguous_area_source_or_unrepresentable_variance(direction):
    with pytest.raises(ValueError):
        _basin_area_modes(
            [("Jan", [1, 3] * u.mm, [False, False])],
            [1, 1] * u.m**2,
            [0.5, 0.5],
            cell_ids=("a", "b"),
            minimum_coverage=1,
            unit=u.mm,
            policy="monthly",
            modes=direction,
        )
