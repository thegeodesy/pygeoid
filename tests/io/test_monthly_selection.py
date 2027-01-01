from dataclasses import replace
from datetime import datetime

import pytest

from pygeoid.io._monthly_coverage import _MonthlyRecord
from pygeoid.io._monthly_selection import _monthly_selection


def test_selection():
    a = _MonthlyRecord(
        "C",
        "R",
        (2024, 12),
        "a",
        datetime(2024, 12, 15),
        datetime(2025, 1, 15),
        datetime(2024, 12, 31),
        "a",
        "a" * 64,
    )
    b = replace(a, edition="b", filename="b", sha256="b" * 64)
    jan = replace(
        a,
        month=(2025, 1),
        start=datetime(2025, 1, 1),
        end=datetime(2025, 2, 1),
        epoch=datetime(2025, 1, 15),
    )
    kw = dict(
        centre="C",
        release="R",
        first=(2024, 12),
        last=(2025, 2),
        pins={(2024, 12): "b"},
    )
    expected = (((2024, 12), b), ((2025, 1), jan), ((2025, 2), None))
    assert _monthly_selection([jan, b, a], **kw) == expected
    assert _monthly_selection([a, jan, b], **kw) == expected
    with pytest.raises(ValueError, match="pin"):
        _monthly_selection([jan, b, a], **(kw | {"pins": {}}))
    with pytest.raises(ValueError, match="Conflicting"):
        _monthly_selection([jan, b, a, replace(b, sha256="c" * 64)], **kw)
    with pytest.raises(ValueError, match="epoch"):
        _monthly_selection([replace(a, epoch=a.end), b, jan], **kw)


def test_monthly_identity_and_pin_types():
    row = _MonthlyRecord(
        "C",
        "R",
        (2024, 1),
        "E",
        datetime(2024, 1, 1),
        datetime(2024, 2, 1),
        datetime(2024, 1, 20),
        "f.gfc",
        "a" * 64,
    )
    kw = dict(centre="C", release="R", first=row.month, last=row.month)
    for change in (
        {"edition": " "},
        {"filename": 1},
        {"epoch": row.epoch.replace(fold=1)},
    ):
        with pytest.raises(ValueError):
            _monthly_selection([replace(row, **change)], pins={}, **kw)
    for bad in ({(2024, True): "E"}, {(2024.0, 1): "E"}, []):
        with pytest.raises(ValueError):
            _monthly_selection([row], pins=bad, **kw)
