"""Fresh-process Colorado replay using synthetic observations only."""

import json
import os
import runpy
import shutil
import subprocess
import sys
from dataclasses import replace
from hashlib import sha256
from math import fsum, sqrt
from pathlib import Path
from stat import S_ISREG
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_allclose
from thegeodesy.gravity import GRS80

import pygeoid
from pygeoid import u
from pygeoid.io import _catalogue, datasets, read_colorado_land, read_gravd_ms05
from pygeoid.io import _colorado_progress as progress
from pygeoid.reductions import NormalGravityReduction

SCRIPT = Path(__file__).resolve().parents[2] / "examples" / "colorado_table1.py"
EXAMPLE = runpy.run_path(str(SCRIPT))
INPUTS = {
    "land": (
        b"38 255 2124.302 979350.125 0042 9999\n"
        b"39 254 1711.402 979535.82 0005 1984\n"
        b"37.5 255.125 2537.202 979177.060 0042 1971\n"
    ),
    "ms05": (
        b"block,line,time(YYYYMMDDHHMMSS.SSS),lat(deg),lon(deg),h(m),g (mGal)\n"
        b"MS05,118,20160901010203001,38,-105,6000,978150\n"
        b"MS05,005,20160901010203000,39.5,-106,7905.590,977665\n"
        b"MS05,118,20160901010203000,37.25,-105,5730.11,978239.065\n"
    ),
}
SETTINGS = (
    b"Synthetic Table 1 | observed minus GRS80 (mGal) | latitude,closed | "
    b"orthometric-proxy H,disturbance h (m) | all rows | population SD,uncentred RMS\n"
)
JOB = "8dc4f3782709da46ad049d70a96fa36d2301a0d9d0a5d6ca172296357c9bf2c9"
UNITS = ["land", "ms05", "report"]


def _prepare(root):
    root.mkdir()
    for unit, data in INPUTS.items():
        (root / f"{unit}.dat").write_bytes(data)


def _verify_inputs(root, settings=SETTINGS):
    # Caller verification precedes any use of the checkpoint or readers.
    root = root.absolute()
    for component in (*reversed(root.parents), root):
        if component.name == ".." or component.is_symlink() or component.is_junction():
            raise ValueError("Unsafe job root")
    if not root.is_dir():
        raise ValueError("Unsafe job root")

    # Both declarations are direct children. Validate all before reading either.
    paths = [root / f"{unit}.dat" for unit in sorted(INPUTS)]
    for path in paths:
        if path.parent != root or path.is_junction():
            raise ValueError("Unsafe input path")
        info = path.lstat()
        if not S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("Unsafe input file")

    declaration = sha256(settings)
    for path in paths:
        file_digest = sha256(path.read_bytes()).hexdigest()
        declaration.update(f"{path.name} {file_digest}\n".encode("ascii"))
    digest = declaration.hexdigest()
    if digest != JOB:
        raise ValueError("Changed synthetic input or settings")
    return digest


def _catalogue_entries():
    for entry in datasets("colorado"):
        unit = entry.file.id.removeprefix("colorado.")
        if unit in INPUTS:
            data = INPUTS[unit]
            file = replace(entry.file, size=len(data), sha256=sha256(data).hexdigest())
            yield replace(entry, file=file)


def _survey(root, unit):
    if unit == "land":
        data = read_colorado_land(root / "land.dat")
        labels = data.year_codes
        counts = dict(
            surveys=len(set(data.survey_ids)), unknown_years=data.years.count(None)
        )
        comparison = "orthometric-proxy"
    else:
        data = read_gravd_ms05(root / "ms05.dat")
        labels = data.time_labels
        counts = dict(lines=len(set(data.line_ids)))
        comparison = "disturbance"

    # Retain row-level decisions from the actual calls made by the example.
    survey = data.readings
    rows = {}

    def trace(*args, **kwargs):
        reduction = NormalGravityReduction(*args, **kwargs)
        assert reduction.field is GRS80 and reduction.law not in rows
        term, result = reduction.signed_term, reduction.result
        assert term.ids == result.ids == survey.gravity.ids
        assert term.mask == result.mask == survey.gravity.mask
        rows[reduction.law] = {
            "term": term.values.nominal.m_as(u.mGal).tolist(),
            "result": result.values.nominal.m_as(u.mGal).tolist(),
        }
        return reduction

    summary = EXAMPLE["_summary"]
    with patch.dict(summary.__globals__, NormalGravityReduction=trace):
        stats = summary(survey, comparison, **counts)
    return {
        "summary": stats,
        "ids": survey.gravity.ids,
        "mask": survey.gravity.mask,
        "labels": labels,
        "height_kind": survey.height.reference.kind,
        "height_m": survey.height.values.nominal.m_as(u.m).tolist(),
        "observed_mgal": survey.gravity.values.nominal.m_as(u.mGal).tolist(),
        "rows": rows,
    }


def _results(state):
    results = {}
    for item in state.outputs:
        raw = (state.root / item.path).read_bytes()
        assert sha256(raw).hexdigest() == item.sha256
        results[item.unit] = json.loads(raw)
    return results


def _execute(root, run, mode, pin, expected_import, tear_result=""):
    assert Path(pygeoid.__file__).resolve() == Path(expected_import)
    assert Path.cwd() != root
    digest = _verify_inputs(root)
    if mode == "resume":
        # Only a torn first write can be resumed without a checkpoint.
        state = progress.resume(root, digest, run, pin or None)
    else:
        if mode not in ("start", "interrupt") or os.path.lexists(root / "table1"):
            raise ValueError("Expected a fresh job")
        state = progress.inspect_progress(root, digest, run)
    _catalogue._DATASETS = tuple(_catalogue_entries())
    if mode == "interrupt" or tear_result:
        write = progress._write

        def tear(path, data):
            if path.parent.name == f".{tear_result}.tmp" and path.name == "result.json":
                write(path, data[: len(data) // 2])
                os._exit(77)
            if (
                mode == "interrupt"
                and path.parent.name == ".ms05.tmp"
                and path.suffix == ".json"
                and path.name != "result.json"
            ):
                write(path, data[: len(data) // 2])
                os._exit(75)
            write(path, data)

        progress._write = tear

    while unit := state.next_unit:
        print(unit, flush=True)
        start = perf_counter_ns()
        if unit == "report":
            saved = _results(state)
            result = EXAMPLE["_compare"](
                {
                    "land": saved["land"]["summary"],
                    "flight": saved["ms05"]["summary"],
                }
            )
        else:
            result = _survey(root, unit)
        data = json.dumps(result, allow_nan=False).encode()
        state = state.commit(
            unit, data, sha256(data).hexdigest(), elapsed_ns=perf_counter_ns() - start
        )
        print(state.sha256, flush=True)


def _invoke(root, run, mode="start", pin=None, *, tear_result=""):
    return subprocess.run(
        [
            sys.executable,
            "-B",
            str(Path(__file__).resolve()),
            str(root),
            run,
            mode,
            "" if pin is None else pin,
            str(Path(pygeoid.__file__).resolve()),
            tear_result,
        ],
        cwd=root.parent,
        text=True,
        capture_output=True,
    )


def _process(root, run, mode="start", pin=None):
    call = _invoke(root, run, mode, pin)
    assert call.returncode == (75 if mode == "interrupt" else 0), call.stderr
    trace = call.stdout.splitlines()
    if mode == "interrupt":
        assert trace[::2] == ["land", "ms05"] and len(trace) == 3
        return trace[1]
    assert trace[::2] == (UNITS[1:] if mode == "resume" and pin else UNITS)
    state = progress.verify_inventory(root, JOB, run, trace[-1])
    assert [entry.unit for entry in state.outputs] == UNITS
    assert all(entry.elapsed_ns > 0 for entry in state.outputs)
    assert {p.name for p in (root / "table1").iterdir()} == set(UNITS)
    return state


def test_input_or_option_change_prevents_execution(tmp_path):
    root = tmp_path / "job"
    _prepare(root)
    assert _verify_inputs(root) == JOB
    with pytest.raises(ValueError, match="settings"):
        _verify_inputs(root, SETTINGS.replace(b"latitude", b"linear"))
    path = root / "land.dat"
    path.write_bytes(INPUTS["land"].replace(b"0042", b"0043"))
    with pytest.raises(ValueError, match="input"):
        _verify_inputs(root)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        _verify_inputs(root)
    assert not (root / "table1").exists()


# Independent GRS80 normals in mGal. Solve for f from J2, then differentiate
# the degree-32 even-zonal potential plus rotation in cylindrical coordinates
# at 60 decimal digits. Degree 40 changes the norm by less than 1e-30 mGal.
# Apply TR8350.2 eq. 4-3 to the surface norm for the latitude series.
# Allow 2e-9 mGal for binary64 operations near 1e6 mGal and subtraction,
# twice that for differencing laws. Allow 1e-11 m (a few operations at 8 km)
# for height statistics. These are arithmetic limits, not measurement errors.
MGAL = 2e-9
METRES = 1e-11
CONTROL = {
    "land": {
        "ids": ["0042/1", "0005/2", "0042/3"],
        "labels": ["9999", "1984", "1971"],
        "counts": {"observations": 3, "surveys": 2, "unknown_years": 1},
        "comparison": "orthometric-proxy",
        "kind": "orthometric",
        "height_m": [2124.302, 1711.402, 2537.202],
        "observed_mgal": [979350.125, 979535.82, 979177.060],
        "latitude": [979337.7127800250, 979553.1341944270, 979166.6536443766],
        "closed": [979337.7008098479, 979553.1246738606, 979166.6393825808],
    },
    "ms05": {
        "ids": [
            "118/20160901010203001",
            "005/20160901010203000",
            "118/20160901010203000",
        ],
        "labels": ["20160901010203001", "20160901010203000", "20160901010203000"],
        "counts": {"observations": 3, "lines": 2},
        "comparison": "disturbance",
        "kind": "ellipsoidal",
        "height_m": [6000, 7905.590, 5730.11],
        "observed_mgal": [978150, 977665, 978239.065],
        "latitude": [978143.9211276714, 977690.2524007624, 978161.3801048753],
        "closed": [978143.8915074779, 977690.2160858011, 978161.3510525320],
    },
}


def _statistics(values):
    n = len(values)
    mean = fsum(values) / n
    return {
        "mean": mean,
        "sd": sqrt(fsum((x - mean) ** 2 for x in values) / n),
        "rms": sqrt(fsum(x * x for x in values) / n),
        "minimum": min(values),
        "maximum": max(values),
    }


def _check_science(results):
    report = results["report"]
    assert report["field"] == "GRS80" and report["law"] == "latitude"
    assert report["matches_expected_comparison"] is False
    differences, sensitivity = {}, {}
    for unit, control in CONTROL.items():
        name = "land" if unit == "land" else "flight"
        actual = results[unit]
        summary = actual["summary"]
        assert report["results"][name] == summary
        assert summary["counts"] == control["counts"]
        assert summary["comparison"] == control["comparison"]
        assert summary["original"]["sha256"] == sha256(INPUTS[unit]).hexdigest()
        assert actual["height_kind"] == control["kind"]
        assert actual["mask"] == [False, False, False]
        for key in ("ids", "labels", "height_m", "observed_mgal"):
            assert actual[key] == control[key]

        expected = {"height_m": _statistics(control["height_m"])}
        for law, column in (("latitude", "gravity_mgal"), ("closed", "closed_mgal")):
            normal = np.array(control[law])
            residual = np.array(control["observed_mgal"]) - normal
            row = actual["rows"][law]
            assert_allclose(row["term"], -normal, rtol=0, atol=MGAL)
            assert_allclose(row["result"], residual, rtol=0, atol=MGAL)
            np.testing.assert_array_equal(np.sign(row["result"]), [1, -1, 1])
            expected[column] = _statistics(residual)
        delta = np.array(control["latitude"]) - control["closed"]
        assert_allclose(
            summary["max_abs_change_mgal"], max(abs(delta)), rtol=0, atol=2 * MGAL
        )
        for key, values in expected.items():
            tol = METRES if key == "height_m" else MGAL
            assert summary[key] == pytest.approx(values, rel=0, abs=tol)
            quantity = "height_m" if key == "height_m" else "gravity_mgal"
            target = sensitivity if key == "closed_mgal" else differences
            for stat, published in zip(
                values, EXAMPLE["PUBLISHED"][name][quantity], strict=True
            ):
                rounded = round(values[stat], 0 if key == "height_m" else 1)
                if rounded != published:
                    target[f"{name}.{quantity}.{stat}"] = dict(
                        rounded=rounded, published=published
                    )

    assert report["differences"] == differences
    assert report["closed_gravity_differences"] == sensitivity
    assert differences["land.height_m.mean"] == {"rounded": 2124, "published": 2134}
    assert differences["flight.height_m.maximum"] == {
        "rounded": 7906,
        "published": 7905,
    }


def _snapshot(root):
    return {
        path.relative_to(root): path.read_bytes() if path.is_file() else None
        for path in (root / "table1").rglob("*")
    }


@pytest.mark.parametrize("substitute", [False, True])
def test_saved_land_requires_pinned_resume(tmp_path, substitute):
    root = tmp_path / "job"
    _prepare(root)
    state = progress.inspect_progress(root, _verify_inputs(root), "saved")
    with patch.object(_catalogue, "_DATASETS", tuple(_catalogue_entries())):
        data = json.dumps(_survey(root, "land")).encode()
    pin = state.commit("land", data, sha256(data).hexdigest(), elapsed_ns=1).sha256
    if substitute:
        land = root / "table1/land"
        result = json.loads(data)
        result["summary"]["gravity_mgal"]["mean"] = 777.0
        changed = json.dumps(result).encode()
        (land / "result.json").write_bytes(changed)
        old = land / f"{pin}.json"
        record = json.loads(old.read_bytes())
        record["outputs"][-1].update(
            size=len(changed), sha256=sha256(changed).hexdigest()
        )
        raw = json.dumps(record, sort_keys=True).encode()
        old.unlink()
        (land / f"{sha256(raw).hexdigest()}.json").write_bytes(raw)

    saved = _snapshot(root)
    if substitute:
        stale = _invoke(root, "saved", "resume", pin)
        assert (
            stale.returncode and not stale.stdout and "Stale checkpoint" in stale.stderr
        )
        assert _snapshot(root) == saved
    for mode in ("start", "interrupt"):
        call = _invoke(root, "saved", mode)
        assert call.returncode and not call.stdout and "fresh job" in call.stderr
        assert _snapshot(root) == saved


@pytest.mark.parametrize("link", ["land.dat", "ms05.dat", "root"])
def test_linked_report_inputs_leave_pending_write_intact(tmp_path, link):
    root = tmp_path / "job"
    _prepare(root)
    call = _invoke(root, "pending", tear_result="report")
    assert call.returncode == 77, call.stderr
    pin = call.stdout.splitlines()[3]
    saved = _snapshot(root)
    if link == "root":
        target = tmp_path / "alias"
        target.symlink_to(root, target_is_directory=True)
        job = target
    else:
        target = root / link
        target.rename(tmp_path / "outside.dat")
        target.symlink_to("../outside.dat")
        job = root

    refused = _invoke(job, "pending", "resume", pin)
    assert refused.returncode and not refused.stdout and "Unsafe" in refused.stderr
    with (
        patch.object(Path, "read_bytes", side_effect=AssertionError),
        pytest.raises(ValueError, match="Unsafe"),
    ):
        _verify_inputs(job)
    assert _snapshot(root) == saved


def test_resume_interrupted_first_write_without_a_checkpoint(tmp_path):
    root = tmp_path / "job"
    _prepare(root)
    first = _invoke(root, "first", tear_result="land")
    assert first.returncode == 77 and first.stdout.splitlines() == ["land"]

    moved = root.rename(tmp_path / "recovery")
    resumed = _process(moved, "first", "resume")

    (event,) = resumed.history
    assert (event.saved, event.first_resumed, event.repeated) == (0, 1, "land")
    assert event.checkpoint_sha256 is None
    _check_science(_results(resumed))


def test_report_restart_verifies_each_named_input(tmp_path):
    root = tmp_path / "job"
    _prepare(root)
    call = _invoke(root, "surveys", tear_result="report")
    assert call.returncode == 77, call.stderr
    trace = call.stdout.splitlines()
    assert trace[::2] == UNITS
    pin = trace[3]
    saved = progress.inspect_progress(root, JOB, "surveys")
    assert saved.torn and saved.next_unit == "report" and saved.sha256 == pin

    # Moving a newline changes both files but preserves their concatenation.
    land, flight = root / "land.dat", root / "ms05.dat"
    ground, airborne = land.read_bytes(), flight.read_bytes()
    land.write_bytes(ground[:-1])
    flight.write_bytes(ground[-1:] + airborne)
    assert land.read_bytes() + flight.read_bytes() == ground + airborne
    rejected = _invoke(root, "surveys", "resume", pin)
    assert rejected.returncode != 0 and not rejected.stdout
    assert "Changed synthetic input" in rejected.stderr
    assert progress.inspect_progress(root, JOB, "surveys") == saved
    with pytest.raises(ValueError, match="input"):
        _verify_inputs(root)
    land.write_bytes(ground)
    with pytest.raises(ValueError, match="input"):
        _verify_inputs(root)

    flight.write_bytes(airborne)
    resumed = _invoke(root, "surveys", "resume", pin)
    assert resumed.returncode == 0, resumed.stderr
    unit, inventory = resumed.stdout.splitlines()
    assert unit == "report"
    state = progress.verify_inventory(root, JOB, "surveys", inventory)
    assert state.outputs[:2] == saved.outputs
    assert [event.repeated for event in state.history] == ["report"]
    _check_science(_results(state))


def test_two_failed_ms05_writes_survive_relocation(tmp_path):
    root = tmp_path / "job"
    _prepare(root)
    first = _invoke(root, "retries", tear_result="ms05")
    assert first.returncode == 77, first.stderr
    land, pin, ms05 = first.stdout.splitlines()
    assert (land, ms05) == ("land", "ms05")
    saved = progress.inspect_progress(root, JOB, "retries")
    assert saved.torn and saved.next_unit == "ms05" and saved.sha256 == pin
    assert len(saved.outputs) == 1 and saved.history == ()

    before = _snapshot(root)
    unpinned = _invoke(root, "retries", "resume", None)
    assert unpinned.returncode and "Stale checkpoint" in unpinned.stderr
    assert not unpinned.stdout and _snapshot(root) == before

    second = _invoke(root, "retries", "resume", pin, tear_result="ms05")
    assert second.returncode == 77, second.stderr
    assert second.stdout.splitlines() == ["ms05"]
    moved = root.rename(tmp_path / "recovery")
    assert not root.exists()
    pending = progress.inspect_progress(moved, JOB, "retries")
    assert pending.torn and pending.next_unit == "ms05" and pending.sha256 == pin
    assert pending.outputs == saved.outputs
    state = _process(moved, "retries", "resume", pin)
    assert state.outputs[:1] == saved.outputs
    assert len(state.history) == 2
    assert state.history[:1] == pending.history
    for event in state.history:
        assert (event.saved, event.first_resumed, event.repeated) == (1, 2, "ms05")
        assert event.checkpoint_sha256 == pin
    _check_science(_results(state))


def test_relocated_and_interrupted_comparisons(tmp_path):
    first = tmp_path / "original"
    _prepare(first)
    direct = _process(first, "uninterrupted")
    reference = _results(direct)
    _check_science(reference)

    # Move only the authorised inputs into a fresh job, removing the original.
    second = tmp_path / "new"
    second.mkdir()
    for unit in INPUTS:
        (first / f"{unit}.dat").rename(second / f"{unit}.dat")
    shutil.rmtree(first)
    assert not first.exists()
    replay = _process(second, "relocated")
    assert _results(replay) == reference

    third = tmp_path / "interrupted"
    _prepare(third)
    pin = _process(third, "restarted", "interrupt")
    land = third / "table1/land"
    committed = {p.name: p.read_bytes() for p in land.iterdir()}
    assert sha256(committed[f"{pin}.json"]).hexdigest() == pin
    partial = third / "table1/.ms05.tmp"
    checkpoint = next(p for p in partial.glob("*.json") if p.name != "result.json")
    with pytest.raises(json.JSONDecodeError):
        json.loads(checkpoint.read_bytes())

    moved = shutil.copytree(third, tmp_path / "recovery")
    shutil.rmtree(third)
    assert not third.exists()
    saved = progress.inspect_progress(moved, JOB, "restarted")
    assert saved.torn and saved.next_unit == "ms05" and saved.sha256 == pin
    resumed = _process(moved, "restarted", "resume", pin)
    assert {
        p.name: p.read_bytes() for p in (moved / "table1/land").iterdir()
    } == committed
    assert _results(resumed) == reference

    # Compare execution records independently of the scientific payload.
    runs = (direct, replay, resumed)
    assert len({state.run_id for state in runs}) == len({s.sha256 for s in runs}) == 3
    assert direct.history == replay.history == ()
    (event,) = resumed.history
    assert (event.saved, event.first_resumed, event.repeated) == (1, 2, "ms05")
    assert event.checkpoint_sha256 == pin


if __name__ == "__main__":
    _execute(Path(sys.argv[1]), *sys.argv[2:])
