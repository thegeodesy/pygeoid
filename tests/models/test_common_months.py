"""Independent calendar-label and sampling-declaration alignment tests."""

import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch

from pygeoid.models import GravityModel, MonthlyGravitySeries
from pygeoid.models._common_months import _common_months


def _series(first, last, rows, centre):
    return MonthlyGravitySeries.from_models(
        rows,
        centre=centre,
        release=f"Release-{centre}",
        first=first,
        last=last,
        min_degree=0,
        max_degree=0,
        complete=True,
    )


def _row(month, start, end, effective, *, scale="tt", value=0):
    lo, hi, epoch = (Epoch(x, scale=scale) for x in (start, end, effective))
    model = GravityModel(
        name=f"Model-{value}",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics([value], [0]),
        errors={"formal": Harmonics([0], [0])},
    )
    return month, (lo, hi), epoch, model


def test_union_intersection_and_original_gap_mask_distinction():
    jan, feb, mar, apr, may = ((2024, n) for n in range(1, 6))
    left = _series(
        jan,
        apr,
        [
            _row(jan, 2451545, 2451546, 2451545),
            _row(feb, 2451546, 2451547, 2451546, value=2),
            _row(apr, 2451548, 2451549, 2451548, value=3),
        ],
        "A",
    )
    right = _series(
        feb,
        may,
        [
            _row(feb, 2451546, 2451547, 2451546, value=4),
            _row(mar, 2451547, 2451548, 2451547, value=5),
            _row(apr, 2451548, 2451549, 2451548, value=6),
        ],
        "B",
    )
    result = _common_months(left, right, policy="union", left_masked=[feb])
    assert result.left is left and result.right is right
    assert [(r.month, r.left_state, r.right_state, r.paired) for r in result.rows] == [
        (jan, "available", "outside", False),
        (feb, "masked", "available", False),
        (mar, "missing", "available", False),
        (apr, "available", "available", True),
        (may, "outside", "missing", False),
    ]
    assert result.rows[0].left.model.coefficients.cosine[0] == 0
    assert set(result.rows[0].left.model.errors) == {"formal"}
    assert result.rows[1].left is left.at_month(feb)
    assert result.rows[2].left.model is None
    assert result.rows[4].left is None
    assert result.rows[3].right is right.at_month(apr)
    intersection = _common_months(left, right, policy="intersection", left_masked=[feb])
    assert intersection.rows == result.rows[1:4]


def test_disjoint_calendars_and_declared_gap_coverage():
    dec, jan, mar = (2023, 12), (2024, 1), (2024, 3)
    window = (Epoch(2451545, scale="tt"), Epoch(2451546, scale="tt"))
    left = _series(dec, jan, [(jan, window, None, None)], "A")
    right = _series(mar, mar, [], "B")
    result = _common_months(left, right, policy="union")
    assert [r.month for r in result.rows] == [dec, jan, mar]
    assert result.rows[1].left.coverage == window
    assert result.rows[1].left_state == "missing"
    assert _common_months(left, right, policy="intersection").rows == ()


@pytest.mark.parametrize(
    "start,end,effective,scale",
    [
        (2451544, 2451547, 2451545, "tt"),
        (2451545, 2451548, 2451545, "tt"),
        (2451545, 2451547, 2451546, "tt"),
        (2451545, 2451547, 2451545, "tai"),
    ],
)
def test_reject_incompatible_paired_sampling(start, end, effective, scale):
    month = (2024, 2)
    left = _series(month, month, [_row(month, 2451545, 2451547, 2451545)], "A")
    right = _series(
        month, month, [_row(month, start, end, effective, scale=scale)], "B"
    )
    with pytest.raises(ValueError, match="sampling"):
        _common_months(left, right, policy="intersection")
    unpaired = _common_months(left, right, policy="union", right_masked=[month])
    assert not unpaired.rows[0].paired
    assert unpaired.rows[0].right is right.at_month(month)


def test_invalid_masks_policies_and_calendar_boundary():
    month, missing = (9999, 11), (9999, 12)
    left = _series(month, missing, [_row(month, 2451545, 2451546, 2451545)], "A")
    right = _series(missing, missing, [], "B")
    assert [r.month for r in _common_months(left, right, policy="union").rows] == [
        month,
        missing,
    ]
    with pytest.raises(ValueError, match="policy"):
        _common_months(left, right, policy="other")
    for mask in ([missing], [(9998, 12)], [month, month], [(9999, 13)]):
        with pytest.raises(ValueError):
            _common_months(left, right, policy="union", left_masked=mask)
