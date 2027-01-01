from dataclasses import FrozenInstanceError, replace
from datetime import datetime

import pytest
from thegeodesy.data import DatasetFile

from pygeoid.io._catalogue import Dataset
from pygeoid.io._monthly_coverage import _MonthlyRecord
from pygeoid.io._series_manifest import _select_series, _SeriesPin


def record(month, edition, digest, *, release="R1"):
    year, m = month
    end = datetime(year + 1, 1, 1) if m == 12 else datetime(year, m + 1, 1)
    return _MonthlyRecord(
        "C",
        release,
        month,
        edition,
        datetime(year, m, 1),
        end,
        datetime(year, m, 15),
        f"{year}-{m}-{edition}.zip",
        digest * 64,
    )


def pin(row, *, member="field.gfc", digest="d" * 64):
    f = DatasetFile(
        f"{row.month}-{row.edition}",
        row.edition,
        row.filename,
        12,
        row.sha256,
        f"https://example.invalid/{row.filename}",
    )
    d = Dataset(
        "x", f, "gravity", "description", "P", "citation", "terms", "digest", "date"
    )
    return _SeriesPin(row, d, member, digest, "offline review")


def descriptor(p):
    return p.dataset, p.member, p.digest


def select(rows, descriptors, pins, **kwargs):
    options = dict(centre="C", release="R1", first=(2024, 12), last=(2025, 3))
    return _select_series(rows, descriptors, pins=pins, **(options | kwargs))


def test_exact_selection_and_undecided_months():
    dec1 = record((2024, 12), "a", "a")
    dec2 = record((2024, 12), "b", "b")
    jan = record((2025, 1), "a", "c")
    feb1 = record((2025, 2), "a", "e")
    feb2 = record((2025, 2), "b", "f")
    other = record((2024, 12), "b", "b", release="R2")
    rows = [feb2, dec2, jan, other, dec1, feb1]
    p = pin(dec2)
    declarations = {dec2: descriptor(p)}
    pins = {dec2.month: p}
    result = select(rows, declarations, pins)
    assert result == select(reversed(rows), declarations, pins)
    assert (result.centre, result.release, result.first, result.last) == (
        "C",
        "R1",
        (2024, 12),
        (2025, 3),
    )
    assert [r[0] for r in result.months] == [
        (2024, 12),
        (2025, 1),
        (2025, 2),
        (2025, 3),
    ]
    assert result.months[0] == ((2024, 12), p, (dec1, dec2))
    assert result.months[1] == ((2025, 1), None, (jan,))
    assert result.months[2] == ((2025, 2), None, (feb1, feb2))
    assert result.months[3] == ((2025, 3), None, ())
    pins.clear()
    declarations.clear()
    assert result.months[0][1].source == "offline review"
    with pytest.raises(FrozenInstanceError):
        result.release = "R2"


def test_stale_scientific_and_member_identity():
    row = record((2024, 12), "a", "a")
    p = pin(row)
    pins = {row.month: p}
    for changed in (
        replace(row, release="R2"),
        replace(row, edition="b"),
        replace(row, epoch=datetime(2024, 12, 16)),
        replace(row, sha256="b" * 64),
    ):
        with pytest.raises(ValueError):
            select([changed], {changed: descriptor(p)}, pins)
    for changed in (
        replace(p, member="different.gfc"),
        replace(p, digest="e" * 64),
        replace(p, dataset=replace(p.dataset, terms="changed terms")),
    ):
        with pytest.raises(ValueError, match="Stale"):
            select([row], {row: descriptor(changed)}, pins)
    with pytest.raises(ValueError):
        select([row], {row: descriptor(p)}, {row.month: replace(p, source=" ")})


def test_refuse_ambiguous_editions_and_aliases():
    dec = record((2024, 12), "a", "a")
    jan = record((2025, 1), "b", "a")
    d, j = pin(dec), pin(jan)
    with pytest.raises(ValueError, match="Conflicting"):
        select([dec, replace(dec, sha256="b" * 64)], {}, {})
    # Same byte identity and member cannot represent two nominal months
    # under differently named catalogue files.
    with pytest.raises(ValueError, match="alias"):
        select(
            [dec, jan],
            {dec: descriptor(d), jan: descriptor(j)},
            {dec.month: d, jan.month: j},
        )
    # Different selected members in one declared archive are distinguishable.
    j = replace(j, member="different.gfc")
    result = select(
        [dec, jan],
        {dec: descriptor(d), jan: descriptor(j)},
        {dec.month: d, jan.month: j},
    )
    assert result.months[1][1] == j
