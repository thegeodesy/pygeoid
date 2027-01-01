from dataclasses import replace
from datetime import datetime, timedelta

import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models import GravityModel
from pygeoid.models._reference_period import _reference_period


def test_duration():
    t = datetime(2020, 1, 1)

    def day(n):
        return t + timedelta(days=n)

    a = GravityModel(
        name="A",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=1 * u.m**3 / u.s**2,
        radius=1 * u.m,
        coefficients=Harmonics([1], [0]),
    )
    b = replace(a, coefficients=Harmonics([3], [0]))
    rows = [
        ("A", a, day(0), day(1)),
        ("B", b, day(1), day(4)),
        ("C", None, day(4), day(5)),
    ]
    result, excluded, windows = _reference_period(
        rows, start=day(0), end=day(5), weighting="duration", gap_policy="skip"
    )
    assert result[2].coefficients.cosine.tolist() == [2.5]
    assert excluded == (("C", "missing"),)
    with pytest.raises(ValueError):
        _reference_period(
            rows, start=day(0), end=day(5), weighting="duration", gap_policy="reject"
        )
    outside = replace(a, coefficients=Harmonics([5], [0]))
    result, excluded, windows = _reference_period(
        [*rows, ("D", outside, day(5), day(6))],
        start=day(0),
        end=day(4),
        weighting="equal",
        gap_policy="reject",
    )
    assert result[2].coefficients.cosine.tolist() == [2.0]
    assert result[3][2] == ("C", None)
    assert result[3][3][1].coefficients.cosine.tolist() == [3.0]
    assert result[4][3].tolist() == [-0.5, -0.5, 1.0]
    assert excluded[-1] == ("D", "outside reference")
    with pytest.raises(ValueError):
        _reference_period(
            rows,
            start=t.replace(fold=1),
            end=day(1),
            weighting="equal",
            gap_policy="skip",
        )
