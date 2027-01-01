import hashlib
from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timedelta

import pytest
from thegeodesy.data import DatasetFile

from pygeoid.io import Dataset, MonthlyModelSelection, VerifiedDataset


def _entry(month, edition, content, *, centre="C", release="RL1"):
    year, number = month
    start = datetime(year, number, 1)
    # Deliberately irregular support across nominal month boundaries.
    end = start + timedelta(days=35)
    epoch = end - timedelta(days=1)
    name = f"m{year}{number:02}-{edition}.gfc"
    digest = hashlib.sha256(content).hexdigest()
    dataset = Dataset(
        "synthetic",
        DatasetFile(
            f"{centre}-{release}-{name}",
            edition,
            f"cache/{name}",
            len(content),
            digest,
            f"https://example.invalid/{name}",
        ),
        "gravity",
        "invented",
        "invented",
        "invented",
        "invented",
        "synthetic bytes",
        "2027-01-01",
    )
    return dict(
        centre=centre,
        release=release,
        month=month,
        start=start,
        end=end,
        epoch=epoch,
        dataset=dataset,
    )


def _select(entries, **options):
    config = dict(centre="C", release="RL1", first=(2024, 12), last=(2025, 3))
    return MonthlyModelSelection.from_catalogue(entries, **(config | options))


def test_inclusive_year_crossing_revised_irregular_and_duplicates():
    dec1 = _entry((2024, 12), "2024a", b"first version")
    dec2 = _entry((2024, 12), "2024b", b"revised version")
    jan = _entry((2025, 1), "2025a", b"january")
    mar = _entry((2025, 3), "2025a", b"march")
    other = _entry((2025, 2), "2025a", b"other release", release="RL2")
    different = _entry((2025, 2), "2025a", b"other centre", centre="D")
    rows = [mar, dec2, jan, dec1, jan, other, different]
    unresolved = _select(rows)
    assert unresolved.unresolved_months == ((2024, 12), (2025, 1))
    assert unresolved.missing_months == ((2025, 2),)
    assert unresolved.duplicate_months == ((2025, 1),)
    assert unresolved.competing_months == ((2024, 12),)
    pins = {(2024, 12): "2024b", (2025, 1): "2025a"}
    s = _select(rows, pins=pins)
    assert s == _select(reversed(rows), pins=pins)
    assert [x[0] for x in s.months] == [(2024, 12), (2025, 1), (2025, 2), (2025, 3)]
    assert (s.centre, s.release, s.first, s.last) == ("C", "RL1", (2024, 12), (2025, 3))
    dec = s.months[0][1]
    assert dec.record.edition == "2024b"
    assert dec.record.start == dec2["start"]
    assert dec.record.end == datetime(2025, 1, 5)
    assert dec.record.epoch == datetime(2025, 1, 4)
    assert dec.record.filename == "m202412-2024b.gfc"
    assert dec.record.sha256 == hashlib.sha256(b"revised version").hexdigest()
    assert dec.dataset == dec2["dataset"]
    assert [r.edition for r in s.months[0][2]] == ["2024a", "2024b"]
    assert len(s.months[1][2]) == 2
    assert s.months[2] == ((2025, 2), None, ())
    assert s.unresolved_months == ()
    pins.clear()
    rows.clear()
    assert s.months[0][1] == dec
    with pytest.raises(FrozenInstanceError):
        s.release = "other"


def test_replay_exact_pin_and_stale_changes():
    original = _entry((2024, 12), "one", b"original")
    selection = _select([original])
    pin = selection.months[0][1]
    assert _select([original], pins={pin.record.month: pin}) == selection
    for changed in (
        original | {"epoch": original["epoch"] - timedelta(days=1)},
        _entry((2024, 12), "one", b"revised same edition"),
        _entry((2024, 12), "two", b"revised edition"),
        original | {"dataset": replace(original["dataset"], terms="new terms")},
    ):
        with pytest.raises(ValueError, match="Stale"):
            _select([changed], pins={pin.record.month: pin})
    with pytest.raises(ValueError, match="Conflicting"):
        _select([original, _entry((2024, 12), "one", b"new hash")])
    with pytest.raises(ValueError, match="Stale"):
        _select([original], pins={(2024, 12): "nonexistent"})


def test_explicit_offline_verification_without_decoding(tmp_path):
    content = b"these synthetic bytes are deliberately not model coefficients"
    row = _entry((2024, 12), "one", content)
    result = _select([row])
    renamed = tmp_path / "relocated.bin"
    renamed.write_bytes(content)
    paths = {(2024, 12): renamed}
    verified = result.verify_local(paths)
    assert isinstance(verified[0][1], VerifiedDataset)
    assert verified[0][1].path == renamed
    assert verified[0][1].dataset == row["dataset"]
    assert verified[1:] == tuple((month, None) for month in result.missing_months)
    with pytest.raises(ValueError, match="local path"):
        result.verify_local({})
    with pytest.raises(ValueError):
        result.verify_local(paths | {(2025, 2): renamed})
    renamed.unlink()
    with pytest.raises(FileNotFoundError):
        result.verify_local(paths)
    renamed.write_bytes(b"X" + content[1:])  # same length but different hash
    with pytest.raises(ValueError):
        result.verify_local(paths)


def test_member_identity_and_invalid_declarations():
    row = _entry((2024, 12), "one", b"container")
    member = row | {"member": "nested/a.gfc", "digest": "a" * 64}
    selection = _select([member])
    pin = selection.months[0][1]
    assert pin.member == "nested/a.gfc" and pin.digest == "a" * 64
    with pytest.raises(ValueError, match="Stale"):
        _select([member | {"digest": "b" * 64}], pins={(2024, 12): pin})
    with pytest.raises(ValueError, match="Conflicting"):
        _select([member, member | {"digest": "b" * 64}])
    for bad in (
        row | {"month": (2024, True)},
        row | {"epoch": row["end"]},
        row | {"member": "../bad", "digest": "a" * 64},
        row | {"member": "a.gfc"},
    ):
        with pytest.raises(ValueError):
            _select([bad])
    for opts in (
        {"first": (2025, 4)},
        {"pins": {(2026, 1): "one"}},
        {"pins": {(2025, 1): "one"}},
        {"centre": ""},
    ):
        with pytest.raises(ValueError):
            _select([row], **opts)


def test_modified_selection_cannot_verify_a_different_release(tmp_path):
    row = _entry((2024, 12), "v1", b"solution")
    local = tmp_path / "copy.gfc"
    local.write_bytes(b"solution")
    selected = _select([row])
    with pytest.raises(ValueError):
        replace(selected, release="RL2").verify_local({(2024, 12): local})
    with pytest.raises(ValueError):
        replace(selected, months=selected.months[:-1]).verify_local({(2024, 12): local})
