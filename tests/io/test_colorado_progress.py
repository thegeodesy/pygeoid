"""Offline integrity controls for the fixed Colorado comparison."""

import json
from hashlib import sha256
from pathlib import Path

import pytest

from pygeoid.io import _colorado_progress as progress

DECLARATION = b"Synthetic Table 1, land H and flight h, GRS80, mGal"
JOB = "5eed1f31456b9e525fab2cc1161e55e1a9337ae621ae3e37e4dae09966d2067b"
RUN = "trial-1"
UNITS = ("land", "ms05", "report")


def inspect(root):
    return progress.inspect_progress(root, JOB, RUN)


def commit(state, unit):
    data = json.dumps({"synthetic": unit}).encode()
    return state.commit(unit, data, sha256(data).hexdigest(), elapsed_ns=123)


def record_path(state):
    return state.root / "table1" / state.outputs[-1].unit / f"{state.sha256}.json"


def rewrite(path, record):
    # Valid file checksum, invalid content. A checksum alone must not suffice.
    data = json.dumps(record, sort_keys=True).encode()
    path.write_bytes(data)
    path.rename(path.with_name(f"{sha256(data).hexdigest()}.json"))


def test_verified_inventory_and_order(tmp_path):
    assert sha256(DECLARATION).hexdigest() == JOB
    state = inspect(tmp_path)
    assert not list(tmp_path.iterdir())
    previous = None
    for unit in UNITS:
        assert state.next_unit == unit
        with pytest.raises(ValueError, match="Incomplete"):
            progress.verify_inventory(tmp_path, JOB, RUN, state.sha256)
        state = commit(state, unit)
        assert inspect(tmp_path) == state
        raw = record_path(state).read_bytes()
        assert sha256(raw).hexdigest() == state.sha256
        record = json.loads(raw)
        assert record["previous_sha256"] == previous
        previous = state.sha256
        assert record["complete"] is (unit == "report")
        assert record["next_unit"] == state.next_unit
        assert record["history"] == []
        assert record["run_id"] == RUN
        assert record["manifest_sha256"] == JOB
        assert record["units"] == list(UNITS)
        assert all(record["software"][k] for k in ("python", "pygeoid", "thegeodesy"))
        assert str(tmp_path) not in raw.decode()

    assert progress.verify_inventory(tmp_path, JOB, RUN, state.sha256) == state
    assert state.next_unit is None
    assert [item["unit"] for item in record["outputs"]] == list(UNITS)
    for item in record["outputs"]:
        data = (tmp_path / item["path"]).read_bytes()
        assert json.loads(data) == {"synthetic": item["unit"]}
        assert item["size"] == len(data)
        assert item["sha256"] == sha256(data).hexdigest()
        assert item["elapsed_ns"] == 123
        assert type(item["write_ns"]) is int and item["write_ns"] >= 0
    with pytest.raises(ValueError, match="stale"):
        progress.verify_inventory(tmp_path, JOB, RUN, record["previous_sha256"])
    with pytest.raises(ValueError, match="resume"):
        progress.resume(tmp_path, JOB, RUN, state.sha256)
    with pytest.raises(ValueError, match="next unit"):
        commit(state, "report")


@pytest.mark.parametrize("digest", [JOB.upper(), JOB[:-1], JOB + "0", "z" * 64, None])
def test_invalid_digest(tmp_path, digest):
    with pytest.raises(ValueError, match="SHA-256"):
        progress.inspect_progress(tmp_path, digest, RUN)


@pytest.mark.parametrize("run", [None, "", "  ", "../other", "/tmp", JOB])
def test_invalid_run_identity(tmp_path, run):
    with pytest.raises(ValueError, match="run ID"):
        progress.inspect_progress(tmp_path, JOB, run)


def test_no_holes_duplicates_or_unverified_output(tmp_path):
    start = inspect(tmp_path)
    for unit in ("ms05", "report", "../land", "/land", "LAND"):
        with pytest.raises(ValueError, match="next unit"):
            commit(start, unit)
    with pytest.raises(ValueError, match="SHA-256"):
        start.commit("land", b"altered", JOB, elapsed_ns=2)
    for invalid in (False, -1, 1.5):
        with pytest.raises(ValueError, match="duration"):
            start.commit("land", DECLARATION, JOB, elapsed_ns=invalid)
    assert not list(tmp_path.iterdir())
    land = commit(start, "land")
    with pytest.raises(ValueError, match="next unit"):
        commit(land, "land")
    with pytest.raises(ValueError, match="Stale"):
        commit(start, "ms05")
    assert inspect(tmp_path) == land


def test_pinned_restart_and_rollback(tmp_path):
    land = commit(inspect(tmp_path), "land")
    changed = sha256(DECLARATION + b", revised").hexdigest()
    for digest, run in ((changed, RUN), (JOB, "other")):
        with pytest.raises(ValueError, match="incompatible"):
            progress.resume(tmp_path, digest, run, land.sha256)
    restarted = progress.resume(tmp_path, JOB, RUN, land.sha256)
    assert restarted.history[0].repeated is None
    ms05 = commit(restarted, "ms05")
    assert inspect(tmp_path) == ms05
    with pytest.raises(ValueError, match="Stale"):
        progress.resume(tmp_path, JOB, RUN, land.sha256)
    (tmp_path / "table1/ms05").rename(tmp_path / "lost")
    with pytest.raises(ValueError, match="Stale"):
        progress.resume(tmp_path, JOB, RUN, ms05.sha256)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("version", 1),
        ("version", True),
        ("units", ["land", "report", "ms05"]),
        ("outputs", []),
        ("previous_sha256", JOB),
        ("next_unit", "report"),
        ("complete", True),
        ("software", {}),
        ("history", [{"repeated": "land"}]),
    ],
)
def test_invalid_state_with_fresh_checksum(tmp_path, key, value):
    path = record_path(commit(inspect(tmp_path), "land"))
    record = json.loads(path.read_bytes())
    record[key] = value
    rewrite(path, record)
    with pytest.raises(ValueError):
        inspect(tmp_path)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("unit", "land"),
        ("path", "../outside"),
        ("path", "/absolute"),
        ("path", "table1/land/result.json"),
        ("size", True),
        ("sha256", JOB),
        ("elapsed_ns", -1),
        ("write_ns", 0.5),
    ],
)
def test_invalid_output_entry(tmp_path, key, value):
    path = record_path(commit(commit(inspect(tmp_path), "land"), "ms05"))
    record = json.loads(path.read_bytes())
    record["outputs"][-1][key] = value
    rewrite(path, record)
    with pytest.raises(ValueError):
        inspect(tmp_path)


@pytest.mark.parametrize("unit", UNITS)
def test_changed_or_missing_completed_output(tmp_path, unit):
    state = inspect(tmp_path)
    for step in UNITS:
        state = commit(state, step)
    result = tmp_path / "table1" / unit / "result.json"
    data = result.read_bytes()
    result.write_bytes(b"!" + data[1:])
    with pytest.raises(ValueError, match="SHA-256"):
        progress.verify_inventory(tmp_path, JOB, RUN, state.sha256)
    result.unlink()
    with pytest.raises(ValueError, match="Incomplete"):
        inspect(tmp_path)


@pytest.mark.parametrize("entry", ["table1", "table1/land", "table1/land/result.json"])
def test_no_linked_directories_or_results(tmp_path, entry):
    commit(inspect(tmp_path), "land")
    path = tmp_path / entry
    other = path.rename(tmp_path / "outside")
    path.symlink_to(other, target_is_directory=other.is_dir())
    with pytest.raises(ValueError, match="directory|regular file"):
        inspect(tmp_path)


def test_reject_broken_chain_and_corrupt_commits_instead_of_fallback(tmp_path):
    land = commit(inspect(tmp_path), "land")
    ms05 = commit(land, "ms05")
    first = record_path(land).parent
    displaced = first.rename(tmp_path / "lost")
    with pytest.raises(ValueError, match="hole"):
        inspect(tmp_path)
    displaced.rename(first)
    # Check corruption with the correct parent still in place.
    original = record_path(ms05).read_bytes()
    record_path(ms05).write_bytes(b"{")
    with pytest.raises(ValueError, match="Corrupt checkpoint"):
        inspect(tmp_path)
    record_path(ms05).write_bytes(original)

    # A different, self-consistent first generation is still the wrong parent.
    record = json.loads(record_path(land).read_bytes())
    record["outputs"][0]["elapsed_ns"] += 1
    rewrite(record_path(land), record)
    with pytest.raises(ValueError, match="incompatible"):
        inspect(tmp_path)


def test_restarts_are_durable_before_the_next_write(tmp_path):
    land = commit(inspect(tmp_path), "land")
    first = progress.resume(tmp_path, JOB, RUN, land.sha256)
    assert inspect(tmp_path) == first
    staging = tmp_path / "table1/.ms05.tmp"
    (marker,) = staging.iterdir()
    with pytest.raises(ValueError, match="Stale"):
        progress.resume(tmp_path, JOB, RUN, JOB)
    assert inspect(tmp_path) == first

    second = progress.resume(tmp_path, JOB, RUN, land.sha256)
    assert inspect(tmp_path) == second
    assert second.outputs == land.outputs and second.sha256 == land.sha256
    assert [event.repeated for event in second.history] == [None, None]
    with pytest.raises(ValueError, match="Stale"):
        commit(first, "ms05")

    marker.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="Corrupt"):
        inspect(tmp_path)
    marker.unlink()
    with pytest.raises(ValueError, match="incompatible"):
        inspect(tmp_path)
    marker.touch()
    completed = commit(second, "ms05")
    assert inspect(tmp_path).history == completed.history == second.history


def test_corruption_before_publish_and_explicit_retry(tmp_path, monkeypatch):
    land = commit(inspect(tmp_path), "land")
    original = progress._write

    def damaged_write(path, data):
        original(path, b"!" + data[1:] if path.name == "result.json" else data)

    with monkeypatch.context() as patch:
        patch.setattr(progress, "_write", damaged_write)
        with pytest.raises(ValueError, match="SHA-256"):
            commit(land, "ms05")
    assert not (tmp_path / "table1/ms05").exists()
    state = inspect(tmp_path)
    assert state.torn and state.sha256 == land.sha256
    with pytest.raises(ValueError, match="resume explicitly"):
        commit(state, "ms05")
    resumed = progress.resume(tmp_path, JOB, RUN, land.sha256)
    assert resumed.history[0].repeated == "ms05"
    assert commit(resumed, "ms05").next_unit == "report"


def test_unbound_first_write_cannot_be_claimed(tmp_path):
    staging = tmp_path / "table1/.land.tmp"
    staging.mkdir(parents=True)
    result = staging / "result.json"
    result.write_bytes(b"{")
    with pytest.raises(ValueError):
        progress.resume(tmp_path, JOB, RUN, None)
    assert result.read_bytes() == b"{"


@pytest.mark.parametrize("failure", ["result", "rename"])
def test_interrupted_first_unit_and_unknown_temporary_file(
    tmp_path, monkeypatch, failure
):
    def interrupt_rename(path, target):
        raise OSError("interrupted publication")

    def interrupt_result(path, data):
        if path.name == "result.json":
            path.write_bytes(b"{")
            raise OSError("interrupted result")
        write(path, data)

    write = progress._write
    start = inspect(tmp_path)
    with monkeypatch.context() as patch:
        if failure == "rename":
            patch.setattr(Path, "rename", interrupt_rename)
        else:
            patch.setattr(progress, "_write", interrupt_result)
        with pytest.raises(OSError, match="interrupted"):
            commit(start, "land")

    staging = tmp_path / "table1/.land.tmp"
    evidence = {path.name: path.read_bytes() for path in staging.iterdir()}
    if failure == "rename":
        assert json.loads(evidence["result.json"]) == {"synthetic": "land"}
        assert len(list(staging.glob("*.json"))) == 2
    else:
        assert evidence["result.json"] == b"{"
    changed = sha256(DECLARATION + b", revised").hexdigest()
    for digest, run in ((changed, RUN), (JOB, "other"), (changed, "other")):
        with pytest.raises(ValueError):
            progress.resume(tmp_path, digest, run, None)
        with pytest.raises(ValueError):
            progress.inspect_progress(tmp_path, digest, run)
        assert {p.name: p.read_bytes() for p in staging.iterdir()} == evidence
    with pytest.raises(ValueError, match="resume explicitly"):
        commit(start, "land")
    state = progress.resume(tmp_path, JOB, RUN, None)
    assert state.next_unit == "land"
    assert state.history[0].saved == 0 and state.history[0].repeated == "land"

    unexpected = staging / "other"
    unexpected.write_bytes(b"preserve")
    with pytest.raises(ValueError, match="Unexpected"):
        commit(state, "land")
    assert unexpected.read_bytes() == b"preserve"
    unexpected.unlink()
    assert commit(state, "land") == inspect(tmp_path)


def test_no_clean_restart_before_land(tmp_path):
    with pytest.raises(ValueError, match="resume"):
        progress.resume(tmp_path, JOB, RUN, None)
    path = record_path(commit(inspect(tmp_path), "land"))
    record = json.loads(path.read_bytes())
    record["history"] = [
        dict(saved=0, first_resumed=1, checkpoint_sha256=None, repeated=None)
    ]
    rewrite(path, record)
    with pytest.raises(ValueError):
        inspect(tmp_path)


def test_duplicate_checkpoint_and_linked_temporary_file(tmp_path):
    land = commit(inspect(tmp_path), "land")
    path = record_path(land)
    duplicate = path.with_name(f"{JOB}.json")
    duplicate.write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match="duplicate"):
        inspect(tmp_path)
    duplicate.unlink()

    staging = tmp_path / "table1/.ms05.tmp"
    staging.mkdir()
    (staging / "result.json").symlink_to(path)
    with pytest.raises(ValueError, match="regular file"):
        progress.resume(tmp_path, JOB, RUN, land.sha256)
    assert sha256(path.read_bytes()).hexdigest() == land.sha256
