from dataclasses import replace
from datetime import datetime as dt

import pytest

from pygeoid.io._monthly_coverage import _monthly_coverage, _MonthlyRecord


def test_coverage():
    dec = _MonthlyRecord(
        "A",
        "R",
        (2019, 12),
        "v1",
        dt(2019, 12, 3),
        dt(2020, 1, 4),
        dt(2019, 12, 17),
        "dec.gfc",
        "a" * 64,
    )
    feb = replace(
        dec,
        month=(2020, 2),
        start=dt(2020, 2, 2),
        end=dt(2020, 3, 2),
        epoch=dt(2020, 2, 29),
        filename="feb.gfc",
    )
    revised = replace(feb, edition="v2", sha256="b" * 64)
    other = replace(dec, centre="B")
    records = [revised, dec, feb, dec, other]
    options = dict(centre="A", release="R", first=(2019, 12), last=(2020, 3))
    result = _monthly_coverage(records, **options)
    assert result == _monthly_coverage(reversed(records), **options)
    assert [x.month for x in result] == [(2019, 12), (2020, 1), (2020, 2), (2020, 3)]
    assert result[0].duplicates and not result[0].competing
    assert result[0].records == (dec, dec)
    assert result[1].records == () and result[3].records == ()
    assert result[2].competing and not result[2].duplicates
    assert result[2].records == (feb, revised)
    assert result[2].records[0].epoch == dt(2020, 2, 29)
    for first, last in [((2020, 13), (2021, 1)), ((2020, 3), (2020, 2))]:
        with pytest.raises(ValueError):
            _monthly_coverage(records, **(options | dict(first=first, last=last)))
    with pytest.raises(ValueError, match="coverage"):
        _monthly_coverage([replace(feb, end=feb.start)], **options)


def test_require_explicit_solution_identity():
    month = (2020, 1)
    for centre, release in [("", "v1"), ("C", None), ("C", " ")]:
        with pytest.raises(ValueError):
            _monthly_coverage([], centre=centre, release=release, first=month, last=month)
