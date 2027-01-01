from dataclasses import replace
from datetime import datetime

import pytest
from thegeodesy.data import DatasetFile

from pygeoid.io._catalogue import Dataset
from pygeoid.io._monthly_coverage import _MonthlyRecord
from pygeoid.io._series_manifest import _series_manifest


def test_leap_gap():
    a = _MonthlyRecord(
        "C",
        "R",
        (2020, 2),
        "v1",
        datetime(2020, 2, 1),
        datetime(2020, 3, 2),
        datetime(2020, 3, 1),
        "a",
        "a" * 64,
    )
    f = DatasetFile("ID", "v1", "a", 1, "a" * 64, "https://example.invalid/a")
    d = Dataset("x", f, "gravity", "x", "p", "cite", "terms", "digest", "date")
    kw = dict(
        centre="C", release="R", first=(2020, 2), last=(2020, 3), pins={(2020, 2): "v1"}
    )
    r = _series_manifest([a], {a: (d, None, "a" * 64)}, **kw)
    assert r[0][1][0] == a and r[1][1] is None
    with pytest.raises(ValueError):
        _series_manifest(
            [a], {a: (replace(d, file=replace(f, filename="b")), None, "a" * 64)}, **kw
        )
    for invalid in ("", "../other", "field/"):
        with pytest.raises(ValueError):
            _series_manifest([a], {a: (d, invalid, "a" * 64)}, **kw)
