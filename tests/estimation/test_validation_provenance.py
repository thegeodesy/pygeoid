import numpy as np
import pytest
from thegeodesy import u

from pygeoid.estimation._height_eligibility import _height_eligibility
from pygeoid.estimation._height_residuals import _eligible_residuals


def test_reason_order_and_excluded_values():
    rows = [
        ("a", "s", [], "held", True, True, True),
        ("b", "t", ["grandparent"], "training", None, False, False),
        ("c", "s", [], "held", True, True, True),
    ]
    kw = dict(
        training=["grandparent"], withheld_strata=["held"], training_complete=True
    )
    mask, reasons = _height_eligibility(rows, **kw)
    assert reasons[1] == (
        "training overlap",
        "stratum not withheld",
        "epoch unknown",
        "datum incompatible",
        "coverage incompatible",
    )
    unknown, reasons = _height_eligibility(rows, **(kw | dict(training_complete=None)))
    assert not unknown.any() and reasons[1][1] == "unknown training provenance"
    for outlier in (1, 1e100):
        mask, reasons, result = _eligible_residuals(
            [3, outlier, 5] * u.m,
            [1] * 3 * u.m,
            [1] * 3 * u.m,
            rows=rows,
            kind="orthometric-geoid",
            groups=["A", "B", "A"],
            valid=[True, False, True],
            datum_compatible=True,
            **kw,
        )
        assert tuple(k for k, m in zip(("a", "b", "c"), mask) if m) == ("a", "c")
        assert reasons[1][-1] == "invalid pair"
        assert result[2]["raw_rms"].magnitude == pytest.approx(np.sqrt(5))
