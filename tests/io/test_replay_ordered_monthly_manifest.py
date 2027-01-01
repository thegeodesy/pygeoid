from dataclasses import replace
from datetime import datetime
from hashlib import sha256
from zipfile import ZipFile

import pytest
from thegeodesy.data import DatasetFile

from pygeoid.io._catalogue import Dataset
from pygeoid.io._monthly_coverage import _MonthlyRecord
from pygeoid.io._monthly_replay import _monthly_manifest_replay


def _raw(c):
    return (
        b"modelname X\nproduct_type gravity_field\nearth_gravity_constant 4e14\n"
        b"radius 6e6\nmax_degree 0\nerrors no\nnorm fully_normalized\n"
        b"tide_system zero_tide\nend_of_head\ngfc 0 0 " + str(c).encode() + b" 0\n"
    )


def _data(path, month, start, end, epoch, *, member, content, edition="v1"):
    payload = path.read_bytes()
    digest = sha256(payload).hexdigest()
    record = _MonthlyRecord(
        "C", "R", month, edition, start, end, epoch, path.name, digest
    )
    dataset = Dataset(
        "test",
        DatasetFile(path.name, edition, path.name, len(payload), digest),
        "gravity",
        "synthetic",
        "provider",
        "citation",
        "terms",
        "digest",
        "2020-12-31",
    )
    return record, (dataset, member, sha256(content).hexdigest())


def _archive(path, first=3, other=4):
    with ZipFile(path, "w") as z:
        z.writestr("chosen.gfc", _raw(first))
        z.writestr("other.gfc", _raw(other))


def _example(tmp_path):
    a = tmp_path / "feb.gfc"
    a.write_bytes(_raw(1))
    b = tmp_path / "apr.zip"
    _archive(b)
    r1, d1 = _data(
        a,
        (2020, 2),
        datetime(2020, 2, 1),
        datetime(2020, 3, 2),
        datetime(2020, 3, 1),
        member=None,
        content=_raw(1),
    )
    r2, d2 = _data(
        b,
        (2020, 4),
        datetime(2020, 4, 2),
        datetime(2020, 5, 1),
        datetime(2020, 4, 19),
        member="chosen.gfc",
        content=_raw(3),
    )
    selection = dict(
        frame="F",
        zero_degrees=(),
        source_limit=2000,
        content_limit=1000,
        centre="C",
        release="R",
        first=(2020, 2),
        last=(2020, 4),
        pins={},
    )
    return [r2, r1], {r1: d1, r2: d2}, {r1: a, r2: b}, selection


def test_order_gaps_and_lazy_snapshots(tmp_path, monkeypatch):
    import pygeoid.io._monthly_replay as replay

    records, descriptors, paths, kw = _example(tmp_path)
    actual = replay._decode
    seen = []

    def tracked(*args):
        seen.append(args[1].name)
        return actual(*args)

    monkeypatch.setattr(replay, "_decode", tracked)
    it = _monthly_manifest_replay(records, descriptors, paths, **kw)
    assert not seen
    month, (record, dataset, model), coverage = next(it)
    assert month == (2020, 2) and record == records[1] and coverage == (record,)
    assert record.end - record.start == datetime(2020, 3, 2) - datetime(2020, 2, 1)
    assert record.epoch == datetime(2020, 3, 1)
    assert model.coefficients.cosine.tolist() == [1]
    assert model.source.sha256 == record.sha256 == dataset.file.sha256
    assert seen == ["feb.gfc"]
    assert next(it) == ((2020, 3), None, ())
    assert seen == ["feb.gfc"]
    month, (record, dataset, model), coverage = next(it)
    assert month == (2020, 4) and record == records[0] and coverage == (record,)
    assert model.coefficients.cosine.tolist() == [3]
    assert model.source.member == "chosen.gfc"
    assert model.source.sha256 == record.sha256
    assert sha256(_raw(3)).hexdigest() in model.source.notes[-1]
    with pytest.raises(StopIteration):
        next(it)
    assert seen == ["feb.gfc", "apr.zip"]


def test_manifest_rejects_stale_member_and_editions(tmp_path):
    records, descriptors, paths, kw = _example(tmp_path)
    r2, r1 = records
    d, member, digest = descriptors[r2]
    wrong = descriptors | {r2: (d, "other.gfc", digest)}
    with pytest.raises(ValueError, match="member"):
        list(_monthly_manifest_replay(records, wrong, paths, **kw))
    # Stale archive detected lazily, including same-size replacement.
    it = _monthly_manifest_replay(records, descriptors, paths, **kw)
    next(it)
    next(it)
    size = paths[r2].stat().st_size
    _archive(paths[r2], first=5)
    assert paths[r2].stat().st_size == size
    with pytest.raises(ValueError):
        next(it)
    # Restore the file, then change only a plain file coefficient at equal size.
    raw = paths[r1].read_bytes()
    paths[r1].write_bytes(raw.replace(b"0 0 1 0", b"0 0 9 0"))
    assert paths[r1].stat().st_size == len(raw)
    with pytest.raises(ValueError):
        next(_monthly_manifest_replay(records, descriptors, paths, **kw))
    different = replace(r2, edition="v2")
    wrong = {
        r1: descriptors[r1],
        different: (replace(d, file=replace(d.file, edition="v2")), member, digest),
    }
    with pytest.raises(ValueError, match="Mixed monthly editions"):
        next(
            _monthly_manifest_replay(
                [r1, different], wrong, paths | {different: paths[r2]}, **kw
            )
        )
    with pytest.raises(ValueError, match="Missing pinned local path"):
        next(_monthly_manifest_replay(records, descriptors, {r1: paths[r1]}, **kw))
    with pytest.raises(ValueError, match="budget"):
        next(
            _monthly_manifest_replay(
                records, descriptors, paths, **(kw | {"source_limit": 1})
            )
        )


def test_manifest_reuses_explicit_zero_degrees(tmp_path):
    # Both months lack degree one. Preserve a single-use declaration
    # through a gap, including for the later file.
    records, _, _, kw = _example(tmp_path)
    refreshed, descriptors, originals = [], {}, {}
    for i, row in enumerate(records):
        path = tmp_path / f"plain{i}.gfc"
        content = _raw(i + 1).replace(b"max_degree 0", b"max_degree 1")
        path.write_bytes(content)
        r, descriptor = _data(
            path, row.month, row.start, row.end, row.epoch, member=None, content=content
        )
        refreshed.append(r)
        descriptors[r] = descriptor
        originals[r] = path
    result = list(
        _monthly_manifest_replay(
            refreshed, descriptors, originals, **(kw | {"zero_degrees": iter([1])})
        )
    )
    assert result[1][1] is None
    for index in (0, 2):
        assert (
            "Degree 1 omitted and set to zero by request"
            in result[index][1][2].source.notes
        )
