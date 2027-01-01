import numpy as np
import pytest
from thegeodesy import u

from pygeoid.estimation._height_eligibility import _height_eligibility
from pygeoid.estimation._height_residuals import _height_residuals


def test_eligibility():
    rows = [
        ("1", "A", (), "hold", True, True, True),
        ("2", "A", ("old",), "hold", True, True, True),
        ("3", "B", (), "hold", None, True, True),
        ("4", "C", (), "hold", True, True, False),
    ]
    kw = dict(training={"old"}, withheld_strata={"hold"}, training_complete=True)
    mask, reasons = _height_eligibility(rows, **kw)
    np.testing.assert_array_equal(mask, [True, False, False, False])
    assert reasons[1] == ("training overlap",) and reasons[2] == ("epoch unknown",)
    np.testing.assert_array_equal(_height_eligibility(rows[::-1], **kw)[0], mask[::-1])
    _, _, pooled, _ = _height_residuals(
        [2, 2, 2, 2] * u.m,
        [1] * 4 * u.m,
        [0] * 4 * u.m,
        kind="orthometric-geoid",
        groups=["r"] * 4,
        valid=[True] * 4,
        independent=mask,
        datum_compatible=True,
    )
    assert pooled["count"] == 1 and pooled["mean"].magnitude == 1
    assert not _height_eligibility(rows, **(kw | {"training_complete": False}))[0].any()


def test_provenance_cannot_be_split_into_characters():
    kw = dict(training={"old"}, withheld_strata={"hold"}, training_complete=True)
    row = ("1", "A", ("old",), "hold", True, True, True)
    with pytest.raises(ValueError):
        _height_eligibility([row], **(kw | {"training": "old"}))
    with pytest.raises(ValueError):
        _height_eligibility([("1", "A", "old", *row[3:])], **kw)
    with pytest.raises(ValueError):
        _height_eligibility([("1", np.nan, (), *row[3:])], **kw)
    assert _height_eligibility(
        [("1", "A", (), "hold", np.bool_(True), True, True)], **kw
    )[0][0]
