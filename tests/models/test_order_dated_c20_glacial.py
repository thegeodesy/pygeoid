from dataclasses import replace
from datetime import datetime

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models import GravityModel, ModelSource
from pygeoid.models._glacial_trend import _correct_months
from pygeoid.models._reference_period import _reference_period


def test_ordered_months():
    jan, feb, mar, apr = (datetime(2020, i, 1) for i in range(1, 5))
    a = GravityModel(
        name="A",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=1 * u.m**3 / u.s**2,
        radius=1 * u.m,
        source=ModelSource("A", "a" * 64),
        coefficients=Harmonics([1, 0, 0, 8, 0, 0], [0] * 6),
        errors={"formal": Harmonics([1] * 6, [0] * 6)},
    )
    b = replace(a, name="B", source=ModelSource("B", "b" * 64))
    months = [(2020, i) for i in (1, 2, 3)]
    rows = [
        (months[0], a, jan, feb, datetime(2020, 1, 11), ()),
        (months[1], None, feb, mar, None, ()),
        (months[2], b, mar, apr, datetime(2020, 3, 11), ()),
    ]
    corrections = {
        key: dict(
            release="v1",
            correction_month=key,
            correction_release="v1",
            correction_source=ModelSource("C20", char * 64),
            value=v,
            errors={"formal": 0.5},
            normalisation="fully_normalized",
            tide_system=a.tide_system,
            gm=a.gm,
            radius=a.radius,
        )
        for key, char, v in [(months[0], "c", 20), (months[2], "d", 40)]
    }
    rate = np.array([0, 0, 0, 0.125, 0, 0]) / u.day
    kw = dict(
        replacements=corrections,
        required_months=(months[0], months[2]),
        reference=jan,
        window=(jan, apr),
        year_days=365.25,
        frame="F",
        body="Earth",
        gm=a.gm,
        radius=a.radius,
        tide_system=a.tide_system,
        identity="synthetic-rate",
    )

    def run(order, **overrides):
        return _correct_months(
            rows, rate, np.zeros(6) / u.day, order=order, **(kw | overrides)
        )

    c20_first, audit = run(("c20", "glacial"))
    trend_first, _ = run(("glacial", "c20"))
    # Epochs 10 and 70 days after Jan 1; trend is .125/day. Corrected
    # C20 is 18.75 and 31.25; reverse order discards the C20 trend.
    for corrected, expected, average in (
        (c20_first, [18.75, 31.25], 25),
        (trend_first, [20, 40], 30),
    ):
        assert corrected[1] == (months[1], None, feb, mar)
        np.testing.assert_array_equal(
            [corrected[i][1].coefficients.cosine[3] for i in (0, 2)], expected
        )
        mean, _, windows = _reference_period(
            corrected, start=jan, end=apr, weighting="equal", gap_policy="skip"
        )
        assert windows == ((jan, feb), (mar, apr))
        assert mean[2].coefficients.cosine[3] == average
        assert corrected[0][1].errors["formal"].cosine[3] == 0.5
    assert audit[1] == (months[1], None)
    evidence = audit[0][1]
    assert evidence["reference"] == jan and evidence["glacial_window"] == (jan, apr)
    assert (
        evidence["monthly_window"] == (jan, feb)
        and evidence["elapsed_years"] == 10 / 365.25
    )
    assert evidence["source"].sha256 == "a" * 64
    assert evidence["replacement"].sha256 == "c" * 64
    assert evidence["source"].notes[-1] == "Glacial subtraction synthetic-rate"
    assert a.coefficients.cosine[3] == 8
    with pytest.raises(ValueError):
        run(("c20", "glacial"), required_months=months)
    with pytest.raises(ValueError):
        run(("c20", "glacial"), frame="different")
    with pytest.raises(ValueError):
        run(("c20", "glacial"), window=(jan, datetime(2020, 3, 11)))
    with pytest.raises(ValueError):
        run(("c20", "c20"))
    duplicate = [
        (m, new, start, end, epoch, prior)
        for (m, _, start, end, epoch, prior), (_, new, _, _) in zip(
            rows, c20_first, strict=True
        )
    ]
    with pytest.raises(ValueError, match="already"):
        _correct_months(
            duplicate, rate, np.zeros(6) / u.day, order=("c20", "glacial"), **kw
        )

    # Changing the rate identity must not allow a second subtraction.
    already = replace(a, source=replace(a.source, notes=("Glacial subtraction old",)))

    def check_row(index, row, pattern):
        series = rows.copy()
        series[index] = row
        with pytest.raises(ValueError, match=pattern):
            _correct_months(
                series, rate, np.zeros(6) / u.day, order=("glacial", "c20"), **kw
            )

    check_row(0, (months[0], already, *rows[0][2:]), "already")
    check_row(1, (months[1], None, jan, mar, None, ()), "Overlapping")
    mixed = corrections | {
        months[2]: corrections[months[2]] | dict(release="v2", correction_release="v2")
    }
    with pytest.raises(ValueError, match="monthly convention"):
        run(("c20", "glacial"), replacements=mixed)
