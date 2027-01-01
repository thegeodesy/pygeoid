import numpy as np
from thegeodesy import u

from pygeoid.estimation._height_residuals import _eligible_residuals


def test_eligible():
    rows = [
        ("a", "s", [], "held", True, True, True),
        ("b", "s", ["parent"], "held", True, True, True),
        ("c", "t", [], "held", True, True, True),
        ("d", "z", [], "held", None, False, False),
    ]
    mask, reasons, result = _eligible_residuals(
        [3, 4, 5, 6] * u.m,
        [1] * 4 * u.m,
        [1] * 4 * u.m,
        rows=rows,
        training=["parent"],
        withheld_strata=["held"],
        training_complete=True,
        kind="orthometric-geoid",
        groups=["A", "B", "A", "B"],
        valid=[True] * 4,
        datum_compatible=True,
    )
    np.testing.assert_array_equal(mask, [True, False, True, False])
    assert "training overlap" in reasons[1] and "epoch unknown" in reasons[3]
    assert result[1]["B"]["count"] == 0
    assert result[2]["raw_rms"].magnitude == np.sqrt(5)


def test_invalid_pair_has_exclusion_reason():
    mask, reasons, result = _eligible_residuals(
        [0, 1] * u.m,
        [1, 1] * u.m,
        [0, 0] * u.m,
        rows=[(i, "s", [], "held", True, True, True) for i in range(2)],
        training=[],
        withheld_strata=["held"],
        training_complete=True,
        kind="orthometric-geoid",
        groups=["A", "A"],
        valid=[True, False],
        datum_compatible=True,
    )
    assert not mask[1] and reasons[1]
    assert result[0].magnitude[0] == -1
