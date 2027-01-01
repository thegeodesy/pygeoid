import socket
from dataclasses import replace
from datetime import datetime
from hashlib import sha256
from importlib import import_module
from zipfile import ZipFile, ZipInfo

import pytest
from thegeodesy.data import DatasetFile

from pygeoid.io._catalogue import Dataset
from pygeoid.io._monthly_coverage import _MonthlyRecord
from pygeoid.io._relocated_series import _relocated_series
from pygeoid.io._series_manifest import _select_series, _SeriesPin


def raw(c):
    return (
        b"modelname Synthetic\nproduct_type gravity_field\n"
        b"earth_gravity_constant 4e14\n"
        b"radius 6e6\nmax_degree 1\nerrors no\nnorm fully_normalized\n"
        b"tide_system zero_tide\nend_of_head\ngfc 0 0 " + str(c).encode() + b" 0\n"
    )


def archived(root, month, edition, coefficient, *, start, end, epoch):
    filename = f"{month[0]}-{month[1]}-{edition}.zip"
    path = root / filename
    member = "internal/chosen.gfc"
    content = raw(coefficient)
    with ZipFile(path, "w") as archive:
        archive.writestr(ZipInfo(member), content)
        archive.writestr(ZipInfo("internal/other.gfc"), raw(9))
    data = path.read_bytes()
    digest = sha256(data).hexdigest()
    record = _MonthlyRecord(
        "C", "R", month, edition, start, end, epoch, filename, digest
    )
    dataset = Dataset(
        "synthetic",
        DatasetFile(
            filename,
            edition,
            filename,
            len(data),
            digest,
            f"https://example.invalid/{filename}",
        ),
        "gravity",
        "synthetic",
        "provider",
        "citation",
        "terms",
        "digest",
        "2026-12-31",
    )
    return _SeriesPin(
        record, dataset, member, sha256(content).hexdigest(), "reviewed"
    ), path


@pytest.fixture
def saved(tmp_path, monkeypatch):
    def forbid(*args, **kwargs):
        raise AssertionError("Unexpected network access")

    monkeypatch.setattr(socket.socket, "connect", forbid)
    monkeypatch.setattr(socket.socket, "connect_ex", forbid)
    original = tmp_path / "old"
    original.mkdir()
    p1, f1 = archived(
        original,
        (2024, 12),
        "v1",
        1,
        start=datetime(2024, 12, 1),
        end=datetime(2025, 1, 2),
        epoch=datetime(2025, 1, 1),
    )
    # Explicitly selected replacement edition has same archive size and
    # member names but different content and digest.
    p2, f2 = archived(
        original,
        (2024, 12),
        "v2",
        2,
        start=datetime(2024, 12, 2),
        end=datetime(2025, 1, 2),
        epoch=datetime(2024, 12, 30),
    )
    p3, f3 = archived(
        original,
        (2025, 2),
        "v1",
        3,
        start=datetime(2025, 2, 2),
        end=datetime(2025, 3, 1),
        epoch=datetime(2025, 2, 15),
    )
    p4, f4 = archived(
        original,
        (2025, 3),
        "v1",
        4,
        start=datetime(2025, 3, 1),
        end=datetime(2025, 4, 1),
        epoch=datetime(2025, 3, 15),
    )
    selection = _select_series(
        [p4.record, p2.record, p1.record, p3.record, p1.record],
        {p.record: (p.dataset, p.member, p.digest) for p in (p2, p3)},
        centre="C",
        release="R",
        first=(2024, 12),
        last=(2025, 3),
        pins={p.record.month: p for p in (p2, p3)},
    )
    relocated = tmp_path / "new"
    original.rename(relocated)
    assert not original.exists()
    paths = {p2.record: relocated / f2.name, p3.record: relocated / f3.name}
    return selection, paths, (p1, p2, p3, p4), relocated / f1.name, relocated / f4.name


def replay(selection, paths, **kw):
    return _relocated_series(
        selection,
        paths,
        **(
            dict(
                frame="F", zero_degrees=iter([1]), source_limit=2000, content_limit=1000
            )
            | kw
        ),
    )


def test_relocated_pins_gaps_revisions_and_unresolved(saved):
    selection, paths, (p1, p2, p3, p4), _, _ = saved
    out = replay(selection, paths)
    assert out.selection is selection
    assert [month for month, _, _ in out.months] == [
        (2024, 12),
        (2025, 1),
        (2025, 2),
        (2025, 3),
    ]
    assert out.months[0][2] == (p1.record, p1.record, p2.record)
    assert out.months[1] == ((2025, 1), None, ())
    assert out.months[3] == ((2025, 3), None, (p4.record,))
    for index, pin, value in [(0, p2, 2), (2, p3, 3)]:
        record, dataset, model = out.months[index][1]
        assert record == pin.record and dataset == pin.dataset
        assert record.epoch == pin.record.epoch
        assert record.start == pin.record.start and record.end == pin.record.end
        assert dataset.file.sha256 == sha256(paths[record].read_bytes()).hexdigest()
        assert model.source.sha256 == record.sha256
        assert model.source.member == pin.member
        assert sha256(raw(value)).hexdigest() == pin.digest
        assert f"Selected content SHA-256 {pin.digest}" in model.source.notes
        assert "Degree 1 omitted and set to zero by request" in model.source.notes
        assert model.coefficients.cosine.tolist() == [value, 0.0, 0.0]
        assert model.coefficients.sine.tolist() == [0.0, 0.0, 0.0]
    # The selected pin retains original review provenance.
    assert out.selection.months[0][1].source == "reviewed"


def test_swapped_edition_same_size_and_late_failure(saved, monkeypatch):
    selection, paths, (_, p2, p3, _), older, _ = saved
    selected = paths[p2.record]
    original = selected.read_bytes()
    replacement = older.read_bytes()
    assert len(original) == len(replacement) and original != replacement
    selected.write_bytes(replacement)
    with pytest.raises(ValueError):
        replay(selection, paths)
    selected.write_bytes(original)

    # Same-length mutation of the final file; a caller never receives
    # the successfully decoded first month as a partial usable series.
    last = paths[p3.record]
    good = last.read_bytes()
    last.write_bytes(good[:-1] + bytes([good[-1] ^ 1]))
    module = import_module("pygeoid.io._relocated_series")
    actual = module._replay_month
    seen = []

    def tracked(record, *args, **kw):
        seen.append(record)
        return actual(record, *args, **kw)

    monkeypatch.setattr(module, "_replay_month", tracked)
    with pytest.raises(ValueError):
        replay(selection, paths)
    assert seen == [p2.record, p3.record]
    last.write_bytes(good)
    assert replay(selection, paths).months[2][1][0] == p3.record


@pytest.mark.parametrize("change", ["member", "digest"])
def test_member_pin_verified_after_relocation(saved, change):
    selection, paths, (_, p2, *_), _, _ = saved
    wrong = replace(
        p2,
        **(
            {"member": "internal/other.gfc"}
            if change == "member"
            else {"digest": "a" * 64}
        ),
    )
    month, _, coverage = selection.months[0]
    stale = replace(selection, months=((month, wrong, coverage), *selection.months[1:]))
    with pytest.raises(ValueError, match="member"):
        replay(stale, paths)


def test_preflight_revalidates_saved_selection_and_path_mapping(saved, monkeypatch):
    selection, paths, (p1, p2, p3, p4), _, unresolved = saved
    module = import_module("pygeoid.io._relocated_series")

    def no_open(*args, **kwargs):
        raise AssertionError("Metadata failure must precede snapshot reads")

    monkeypatch.setattr(module, "_replay_month", no_open)
    month, _, coverage = selection.months[0]
    stale = replace(
        p2, dataset=replace(p2.dataset, file=replace(p2.dataset.file, edition="v1"))
    )
    for invalid in (
        replace(selection, months=((month, stale, coverage), *selection.months[1:])),
        replace(selection, months=selection.months[::-1]),
        replace(selection, months=selection.months[:-1]),
        replace(selection, months=((month, p2, (p1.record,)), *selection.months[1:])),
    ):
        with pytest.raises(ValueError):
            replay(invalid, paths)
    for wrong_paths in (
        {p2.record: paths[p2.record]},
        paths | {p4.record: unresolved},
        paths | {p3.record: paths[p2.record]},
    ):
        with pytest.raises(ValueError):
            replay(selection, wrong_paths)
    with pytest.raises(ValueError, match="budget"):
        replay(selection, paths, source_limit=0)


def test_missing_selected_file_and_size_limits(saved):
    selection, paths, (_, p2, p3, _), _, _ = saved
    with pytest.raises(ValueError):
        replay(selection, paths, source_limit=1)
    with pytest.raises(ValueError):
        replay(selection, paths, content_limit=1)
    paths[p3.record].unlink()
    with pytest.raises(FileNotFoundError):
        replay(selection, paths)
    # An absent selected file is not converted into a catalogue gap.
    assert selection.months[2][1] is p3
    assert selection.months[0][1] is p2


def test_all_undecided_remains_explicit(saved):
    selection, _, (p1, _, _, p4), _, _ = saved
    undecided = _select_series(
        [p1.record, p4.record],
        {},
        centre=selection.centre,
        release=selection.release,
        first=selection.first,
        last=selection.last,
        pins={},
    )
    result = replay(undecided, {})
    assert result.selection is undecided
    assert all(item[1] is None for item in result.months)
    assert result.months[0][2] == (p1.record,)
    assert result.months[1][2] == ()


def test_relocate_public_monthly_selection(saved):
    from pygeoid.io import MonthlyModelSelection

    _, paths, (p1, p2, p3, _), _, _ = saved
    entries = []
    for pin in (p1, p2, p3):
        r = pin.record
        entries.append(
            dict(
                centre=r.centre,
                release=r.release,
                month=r.month,
                start=r.start,
                end=r.end,
                epoch=r.epoch,
                dataset=pin.dataset,
                member=pin.member,
                digest=pin.digest,
            )
        )
    chosen = MonthlyModelSelection.from_catalogue(
        entries,
        centre="C",
        release="R",
        first=(2024, 12),
        last=(2025, 2),
        pins={(2024, 12): "v2"},
    )
    out = replay(chosen, paths)
    assert out.selection is chosen
    assert [
        None if row is None else row[2].coefficients.cosine[0]
        for _, row, _ in out.months
    ] == [2, None, 3]
