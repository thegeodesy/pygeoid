import sys
from datetime import datetime, timedelta
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile, ZipInfo

import pytest
from thegeodesy.data import DatasetFile

from pygeoid.io import Dataset, MonthlyModelSelection, _catalogue, fetch_datasets


def _raw(c):
    return (
        b"modelname Synthetic\nproduct_type gravity_field\n"
        b"earth_gravity_constant 4e14\nradius 6e6\nmax_degree 0\n"
        b"errors no\nnorm fully_normalized\ntide_system zero_tide\n"
        b"end_of_head\ngfc 0 0 " + str(c).encode() + b" 0\n"
    )


def _entry(month, edition, coefficient, release="RL1"):
    start = datetime(*month, 1)
    member = "inside/chosen.gfc"
    content = _raw(coefficient)
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        archive.writestr(ZipInfo(member), content)
        archive.writestr(ZipInfo("inside/other.gfc"), _raw(9))
    original = buffer.getvalue()
    name = f"{month[0]}-{month[1]:02d}-{edition}.zip"
    dataset = Dataset(
        "synthetic",
        DatasetFile(
            f"{release}-{name}",
            edition,
            f"cache/{name}",
            len(original),
            sha256(original).hexdigest(),
            f"https://example.invalid/{release}/{name}",
        ),
        "gravity",
        "synthetic",
        "provider",
        "citation",
        "terms",
        "synthetic bytes",
        "2027-01-01",
    )
    return dict(
        centre="C",
        release=release,
        month=month,
        start=start,
        end=start + timedelta(days=34),
        epoch=start + timedelta(days=15),
        dataset=dataset,
        member=member,
        digest=sha256(content).hexdigest(),
    ), original


def test_open_relocated_explicit_fetch_and_recovery(tmp_path, monkeypatch):
    old, old_bytes = _entry((2024, 12), "v1", 1)
    revised, revised_bytes = _entry((2024, 12), "v2", 2)
    feb, feb_bytes = _entry((2025, 2), "v1", 3)
    other, other_bytes = _entry((2025, 1), "v1", 4, release="RL2")
    rows = [old, revised, old, feb, other]
    selection = MonthlyModelSelection.from_catalogue(
        rows,
        centre="C",
        release="RL1",
        first=(2024, 12),
        last=(2025, 2),
        pins={(2024, 12): "v2"},
    )
    monkeypatch.setattr(
        _catalogue,
        "_DATASETS",
        tuple(row["dataset"] for row in (old, revised, feb, other)),
    )
    responses = {
        row["dataset"].file.url: data
        for row, data in (
            (old, old_bytes),
            (revised, revised_bytes),
            (feb, feb_bytes),
            (other, other_bytes),
        )
    }
    selected = (revised["dataset"], feb["dataset"])
    keys = [(d.file.id, d.file.edition) for d in selected]
    cache = tmp_path / "original"
    calls = []

    # Mock the optional transport, not DatasetFile.fetch or local replay.
    # This also exercises the staging/verification path without needing
    # the fetch extra or contacting a provider.
    def retrieve(*, url, known_hash, path, fname, downloader):
        output = Path(path) / fname
        downloader(url, output, None)
        assert known_hash == "sha256:" + sha256(output.read_bytes()).hexdigest()
        return str(output)

    monkeypatch.setitem(sys.modules, "pooch", SimpleNamespace(retrieve=retrieve))

    def interrupted(url, output, pooch):
        calls.append(url)
        if url == selected[-1].file.url:
            Path(output).write_bytes(b"partial")
            raise ConnectionError("mock interrupted transfer")
        Path(output).write_bytes(responses[url])

    with pytest.raises(OSError):
        fetch_datasets(keys, root=cache, downloader=interrupted)
    assert (cache / selected[0].file.filename).read_bytes() == revised_bytes
    assert not (cache / selected[-1].file.filename).exists()
    month_paths = {
        row["month"]: cache / row["dataset"].file.filename for row in (revised, feb)
    }
    with pytest.raises(FileNotFoundError):
        selection.open(month_paths, frame="F")

    def complete(url, output, pooch):
        calls.append(url)
        Path(output).write_bytes(responses[url])

    fetched = fetch_datasets(keys, root=cache, downloader=complete)
    assert calls == [selected[0].file.url, selected[1].file.url, selected[1].file.url]
    assert [v.dataset for v in fetched] == list(selected)
    relocated = cache.rename(tmp_path / "relocated")
    paths = {
        row["month"]: relocated / row["dataset"].file.filename for row in (revised, feb)
    }
    # The saved selection must not consult a changed default catalogue.
    monkeypatch.setattr(_catalogue, "_DATASETS", (old["dataset"], other["dataset"]))
    result = selection.open(paths, frame="F")
    assert result.selection is selection
    assert result.months[1] == ((2025, 1), None, ())
    assert [r.edition for r in result.months[0][2]] == ["v1", "v1", "v2"]
    for index, row, coefficient in ((0, revised, 2), (2, feb, 3)):
        record, dataset, model = result.months[index][1]
        assert dataset == row["dataset"] and record.edition == dataset.file.edition
        assert (record.start, record.end, record.epoch) == (
            row["start"],
            row["end"],
            row["epoch"],
        )
        assert (
            model.source.sha256 == sha256(paths[record.month].read_bytes()).hexdigest()
        )
        assert model.source.member == row["member"]
        assert f"Selected content SHA-256 {row['digest']}" in model.source.notes
        assert (
            model.coefficients.cosine.tolist() == [coefficient] and model.frame == "F"
        )

    assert len(old_bytes) == len(revised_bytes)
    path = paths[(2024, 12)]
    path.write_bytes(old_bytes)

    def forbid_decode(*args, **kwargs):
        raise AssertionError("A mismatched original cannot reach coefficient decoding")

    with monkeypatch.context() as patch:
        patch.setattr("pygeoid.io._monthly_replay._decode", forbid_decode)
        with pytest.raises(ValueError):
            selection.open(paths)
    assert path.read_bytes() == old_bytes
    path.write_bytes(revised_bytes)
    last = paths[(2025, 2)]
    last.write_bytes(feb_bytes[:-1] + bytes([feb_bytes[-1] ^ 1]))
    with pytest.raises(ValueError):
        selection.open(paths)
    last.write_bytes(feb_bytes)
    assert selection.open(paths).months[2][1][2].coefficients.cosine.tolist() == [3]
    assert len(calls) == 3
    for bad in ({}, paths | {(2025, 1): path}):
        with pytest.raises(ValueError, match="selected month"):
            selection.open(bad)
    with pytest.raises(ValueError, match="budget"):
        selection.open(paths, source_limit=1)
    with pytest.raises(ValueError, match="budget"):
        selection.open(paths, content_limit=1)


def test_unresolved_month():
    one, _ = _entry((2025, 1), "v1", 1)
    two, _ = _entry((2025, 1), "v2", 2)
    selection = MonthlyModelSelection.from_catalogue(
        [one, two], centre="C", release="RL1", first=(2025, 1), last=(2025, 2)
    )
    out = selection.open({})
    assert out.selection is selection and len(out.months[0][2]) == 2
    assert out.months[0][1] is None and out.months[1] == ((2025, 2), None, ())
    with pytest.raises(ValueError):
        selection.open({(2025, 1): "unknown"})
