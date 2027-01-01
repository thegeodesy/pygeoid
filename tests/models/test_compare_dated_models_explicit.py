from dataclasses import replace

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch

from pygeoid.models import GravityModel, ModelSource
from pygeoid.models._monthly_stack import _compare_dated_models


def test_match_epoch_not_month_name():
    m = GravityModel(
        name="monthly",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4 * u.m**3 / u.s**2,
        radius=3 * u.m,
        coefficients=Harmonics([1, 2, 3, 4, 0, 0], [0, 0, 4, 0, 0, 0]),
        source=ModelSource("monthly", "a" * 64),
    )
    s = replace(
        m,
        name="instantaneous",
        coefficients=Harmonics([1, -1, 2], [0, 0, 2]),
        source=ModelSource("snapshot", "b" * 64),
    )
    jan = Epoch(2451545, scale="tt")
    mar = Epoch(2451605, scale="tt")
    monthly = [("Jan", jan, m), ("Feb", None, None), ("Mar", mar, m)]
    snapshots = [
        ("Mar", mar, "instantaneous", s),
        ("Feb", None, None, None),
        ("Jan", jan, "instantaneous", s),
    ]
    kw = dict(min_degree=1, max_degree=1, complete=True)
    result = list(_compare_dated_models(monthly, snapshots, **kw))
    assert [x.label for x in result] == ["Jan", "Feb", "Mar"]
    assert result[1].monthly_spectrum is result[1].instantaneous_spectrum is None
    assert result[1].monthly_solution is result[1].instantaneous_snapshot is None
    for row in (result[0], result[2]):
        assert row.monthly_solution is m and row.instantaneous_snapshot is s
        assert (
            row.monthly_solution.degree == 2 and row.instantaneous_snapshot.degree == 1
        )
        assert row.monthly_epoch == row.snapshot_epoch
        np.testing.assert_array_equal(row.monthly_spectrum.degree, [1])
        np.testing.assert_allclose(
            row.monthly_spectrum.power, [2**2 + 3**2 + 4**2], rtol=2e-15
        )
        np.testing.assert_allclose(
            row.instantaneous_spectrum.power, [1 + 4 + 4], rtol=2e-15
        )

    for bad in [
        [("Jan", Epoch(2451545, 1e-6, scale="tt"), "instantaneous", s), *snapshots[:2]],
        [("Jan", jan, "interval-mean", s), *snapshots[:2]],
        [("Jan", jan, "instantaneous", replace(s, radius=2 * u.m)), *snapshots[:2]],
        [
            (
                "Jan",
                jan,
                "instantaneous",
                replace(
                    s, source=ModelSource("snapshot", "b" * 64, notes=("omitted",))
                ),
            ),
            *snapshots[:2],
        ],
        snapshots + [snapshots[0]],
        snapshots[:-1],
    ]:
        with pytest.raises(ValueError):
            list(_compare_dated_models(monthly, bad, **kw))
    with pytest.raises(ValueError):
        list(_compare_dated_models(monthly, snapshots, **(kw | {"max_degree": 2})))
    with pytest.raises(ValueError):
        list(_compare_dated_models(monthly, snapshots, **(kw | {"complete": False})))

    # A snapshot at a month with no monthly solution is retained but does
    # not make the monthly gap into an instantaneous substitute.
    feb = Epoch(2451575, scale="tt")
    snapshot_only = list(
        _compare_dated_models(
            monthly,
            [snapshots[0], ("Feb", feb, "instantaneous", s), snapshots[2]],
            **kw,
        )
    )[1]
    assert (
        snapshot_only.monthly_solution is None
        and snapshot_only.instantaneous_snapshot is s
    )
    assert (
        snapshot_only.monthly_spectrum is snapshot_only.instantaneous_spectrum is None
    )
