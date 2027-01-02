"""Offline whole-set verification precedes any temporal-series decoding."""

from datetime import datetime, timedelta
from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile

import pytest
from thegeodesy.data import DatasetFile

from pygeoid.io import Dataset, MonthlyModelSelection
from pygeoid.io._series_pin_set import _replay_series_pin_set, _series_pin_set

LIMITS = dict(source_limit=3000, content_limit=1000)


def _raw(c):
    return (
        "modelname Synthetic\nproduct_type gravity_field\nearth_gravity_constant 4e14\n"
        "radius 6e6\nmax_degree 0\nerrors no\nnorm fully_normalized\n"
        f"tide_system zero_tide\nend_of_head\ngfc 0 0 {c} 0\n"
    ).encode()


def _archive(content):
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        for member, raw in content.items():
            archive.writestr(member, raw)
    return buffer.getvalue()


def _entry(month, filename, raw, *, member=None, content=None):
    start = datetime(*month, 2)
    d = Dataset(
        "synthetic",
        DatasetFile(
            f"month-{month}",
            "v1",
            filename,
            len(raw),
            sha256(raw).hexdigest(),
            f"https://example.invalid/{filename}",
        ),
        "gravity",
        "synthetic",
        "provider",
        "citation",
        "terms",
        "digest",
        "2025-01-01",
    )
    return dict(
        month=month,
        centre="C",
        release="R",
        start=start,
        end=start + timedelta(days=20),
        epoch=start + timedelta(days=9),
        dataset=d,
        member=member,
        digest=sha256(raw if content is None else content).hexdigest(),
    )


def _selection(entries):
    return MonthlyModelSelection.from_catalogue(
        entries, centre="C", release="R", first=(2024, 12), last=(2025, 2)
    )


@pytest.fixture
def relocated(tmp_path):
    first, last = _raw(2), _raw(3)
    archive = _archive({"nested/chosen.gfc": last, "other.gfc": _raw(9)})
    root = tmp_path / "old"
    (root / "nested").mkdir(parents=True)
    (root / "nested/first.gfc").write_bytes(first)
    (root / "nested/last.zip").write_bytes(archive)
    entries = [
        _entry((2024, 12), "nested/first.gfc", first),
        _entry(
            (2025, 2),
            "nested/last.zip",
            archive,
            member="nested/chosen.gfc",
            content=last,
        ),
    ]
    selection = _selection(entries)
    return selection, root.rename(tmp_path / "new"), entries


def test_relocated_whole_set_and_late_mutation(relocated, monkeypatch):
    selection, root, entries = relocated
    # The preflight is verification only: not even the first model is decoded.
    with monkeypatch.context() as m:

        def no_decode(*args, **kwargs):
            raise AssertionError("Preflight must not decode")

        m.setattr("pygeoid.io._monthly_replay._decode", no_decode)
        checked = _series_pin_set(selection, root, **LIMITS)
        assert checked.selection is selection
        assert checked.months[1] == ((2025, 1), None, None, ())
        for row, entry in zip(
            (checked.months[0], checked.months[2]), entries, strict=True
        ):
            month, pin, path, coverage = row
            assert month == entry["month"]
            assert pin.digest == entry["digest"]
            assert sha256(path.read_bytes()).hexdigest() == pin.record.sha256
            assert coverage == (pin.record,)
        # Change only the last file at equal length. There is no early decode.
        path = checked.months[2][2]
        raw = path.read_bytes()
        path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
        with pytest.raises(ValueError):
            _replay_series_pin_set(
                selection, root, frame="F", zero_degrees=(), **LIMITS
            )
        path.write_bytes(raw)
    result = _replay_series_pin_set(
        selection, root, frame="F", zero_degrees=(), **LIMITS
    )
    assert result.selection is selection
    assert [
        None if replay is None else replay[2].coefficients.cosine.tolist()
        for _, replay, _ in result.months
    ] == [[2], None, [3]]
    assert result.months[2][1][2].source.member == "nested/chosen.gfc"


def test_conflicting_duplicate_target_precedes_reads(tmp_path, monkeypatch):
    a, b = _raw(1), _raw(2)
    selection = _selection(
        [
            _entry((2024, 12), "same.gfc", a),
            _entry((2025, 2), "same.gfc", b),
        ]
    )

    def no_read(*args, **kwargs):
        raise AssertionError("Duplicate target must fail before file checks")

    monkeypatch.setattr(DatasetFile, "verify", no_read)
    with pytest.raises(ValueError, match="Conflicting original"):
        _series_pin_set(selection, tmp_path, **LIMITS)


def test_shared_archive_distinct_members_permitted(tmp_path):
    raw = _archive({"a.gfc": _raw(1), "b.gfc": _raw(2)})
    (tmp_path / "shared.zip").write_bytes(raw)
    selection = _selection(
        [
            _entry((2024, 12), "shared.zip", raw, member="a.gfc", content=_raw(1)),
            _entry((2025, 2), "shared.zip", raw, member="b.gfc", content=_raw(2)),
        ]
    )
    checked = _series_pin_set(selection, tmp_path, **LIMITS)
    assert checked.months[0][2] == checked.months[2][2]
    assert checked.months[0][1].digest != checked.months[2][1].digest
    result = _replay_series_pin_set(
        selection, tmp_path, frame=None, zero_degrees=(), **LIMITS
    )
    assert [
        v[1][2].coefficients.cosine[0] for v in (result.months[0], result.months[2])
    ] == [1, 2]


def test_wrong_member_pin_and_empty_or_budget(relocated, tmp_path):
    selection, root, entries = relocated
    bad = dict(entries[-1], digest="0" * 64)
    wrong = _selection([entries[0], bad])
    with pytest.raises(ValueError, match="member"):
        _series_pin_set(wrong, root, **LIMITS)
    for limits in (
        dict(source_limit=0, content_limit=1),
        dict(source_limit=1, content_limit=1000),
        dict(source_limit=3000, content_limit=1),
    ):
        with pytest.raises(ValueError):
            _series_pin_set(selection, root, **limits)
    empty = _selection([])
    assert all(
        p is None and path is None
        for _, p, path, _ in _series_pin_set(
            empty, tmp_path / "absent", **LIMITS
        ).months
    )
