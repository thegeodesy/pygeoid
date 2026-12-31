"""Synthetic controls for the portable Colorado declaration and offline preflight."""

import json
import socket
import subprocess
import sys
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest
from thegeodesy.data import DatasetManifest
from thegeodesy.data.records import load_record, save_record

import pygeoid
from pygeoid.io import _catalogue, datasets, verify_datasets
from pygeoid.io._colorado_job import load_job, prepare_job, save_job, verify_job

ORIGINALS = {
    "colorado.land": b"38 255 6000 978150 0005 9999\n",
    "colorado.ms05": (
        b"block,line,time(YYYYMMDDHHMMSS.SSS),lat(deg),lon(deg),h(m),g (mGal)\n"
        b"MS05,111,20160901010203001,38,-105,6000,978150\n"
    ),
    "colorado.refb": b"2 0 -1.0D-06 0\n",
    "colorado.gpsbm": b"benchmark A\n",
}


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Preflight must not retrieve, decode or reduce observations")

    monkeypatch.setattr(socket, "getaddrinfo", unexpected)
    monkeypatch.setattr(socket.socket, "connect", unexpected)
    monkeypatch.setattr(socket.socket, "connect_ex", unexpected)
    monkeypatch.setattr("pygeoid.io.read_colorado_land", unexpected)
    monkeypatch.setattr("pygeoid.io.read_gravd_ms05", unexpected)
    monkeypatch.setattr("thegeodesy.gravity.normal_gravity", unexpected)


@pytest.fixture
def originals(tmp_path, monkeypatch):
    root = tmp_path / "first"
    entries = []
    for entry in datasets("colorado"):
        data = ORIGINALS[entry.file.id]
        file = replace(entry.file, size=len(data), sha256=sha256(data).hexdigest())
        path = root / file.filename
        path.parent.mkdir(parents=True)
        path.write_bytes(data)
        entries.append(replace(entry, file=file))
    monkeypatch.setattr(_catalogue, "_DATASETS", tuple(entries))
    keys = [(entry.file.id, entry.file.edition) for entry in entries]
    return root, verify_datasets(keys, root=root)


def _checksum(payload):
    # Independent encoding of the wire payload, excluding the checksum itself.
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return sha256(encoded.encode("ascii")).hexdigest()


def test_complete_identity_and_unordered_mappings(originals, tmp_path):
    root, verified = originals
    job = prepare_job(verified, root=root)
    path = tmp_path / "job.json"
    save_job(path, job)

    assert isinstance(job.manifest, DatasetManifest)
    assert job.manifest.entries == tuple(item.dataset.file for item in verified)
    raw = path.read_text(encoding="utf-8")
    assert str(root) not in raw
    payload = json.loads(raw, object_pairs_hook=lambda pairs: dict(reversed(pairs)))
    assert payload.pop("sha256") == job.digest == _checksum(payload)
    payload["sha256"] = job.digest
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    reopened = load_job(path)
    assert reopened == job
    assert reopened.digest == job.digest
    assert verify_job(reopened, verified, root=root) == {
        key: item.path for key, item in zip(ORIGINALS, verified, strict=True)
    }

    data = load_record(path)
    assert data["manifest"] == job.manifest
    assert data["reduction_inputs"] == ("colorado.land", "colorado.ms05")
    assert data["verification_only"] == ("colorado.refb", "colorado.gpsbm")
    assert data["work_units"] == ("land", "ms05", "report")
    assert data["software"]["python"] == ">=3.12"
    assert "thegeodesy>=0.0.20" in data["software"]["packages"]
    assert data["field"] == "GRS80"
    assert (data["law"], data["sensitivity_law"]) == ("latitude", "closed")
    assert data["land"]["comparison"] == "orthometric-proxy"
    assert data["ms05"]["comparison"] == "disturbance"
    assert data["ms05"]["time_scale"] is None
    assert data["uncertainty"] is data["permanent_tide"] is None
    assert data["units"]["gravity"] == "mGal"
    assert data["units"]["height"] == "m"
    assert data["statistics"]["retain_unrounded"] is True
    assert "closed_gravity_differences" in data["outputs"]["report"]


@pytest.mark.parametrize("version", ["0.0.9", "0.0.19", "0.0.20.dev1", "0.0.20rc1"])
def test_incompatible_thegeodesy_blocks_preparation_and_replay(
    originals, tmp_path, monkeypatch, version
):
    root, verified = originals
    job = prepare_job(verified, root=root)
    path = tmp_path / "job"
    save_job(path, job)

    monkeypatch.setattr("thegeodesy.__version__", version)
    reopened = load_job(path)
    assert reopened.digest == job.digest
    with pytest.raises(ValueError, match=r"thegeodesy>=0\.0\.20"):
        prepare_job(verified, root=root)

    # Even a report-only restart must preflight independently resolved inputs.
    monkeypatch.setattr(_catalogue, "_DATASETS", ())
    with pytest.raises(ValueError, match=r"thegeodesy>=0\.0\.20"):
        verify_job(reopened, verified, root=root)


@pytest.mark.parametrize(
    "version", ["0.0.20", "0.0.20+local", "0.0.20.post1", "0.0.21"]
)
def test_compatible_thegeodesy_preserves_identity(originals, monkeypatch, version):
    root, verified = originals
    job = prepare_job(verified, root=root)

    monkeypatch.setattr("thegeodesy.__version__", version)
    assert prepare_job(verified, root=root).digest == job.digest
    assert tuple(verify_job(job, verified, root=root)) == tuple(ORIGINALS)


def test_exact_pygeoid_version_required(originals, tmp_path):
    root, verified = originals
    data = prepare_job(verified, root=root).record()
    packages = data["software"]["packages"]
    assert packages[0] == f"pygeoid=={pygeoid.__version__}"
    data["software"]["packages"] = (f"{packages[0]}.1", *packages[1:])

    path = tmp_path / "other-version"
    save_record(path, data)
    with pytest.raises(ValueError, match="settings"):
        load_job(path)


def test_tighter_comparison_preserves_previous_job(originals, tmp_path):
    root, verified = originals
    first = prepare_job(verified, root=root)
    path = tmp_path / "first.json"
    save_job(path, first)
    original = path.read_bytes()

    tighter = replace(first, gravity_atol_mgal=1e-9)
    assert tighter.digest != first.digest
    with pytest.raises(FileExistsError):
        save_job(path, tighter)
    assert path.read_bytes() == original
    second = tmp_path / "second.json"
    save_job(second, tighter)
    assert load_job(second).digest == tighter.digest
    assert load_job(path).gravity_atol_mgal == 2e-9
    verify_job(load_job(second), verified, root=root)


def test_fresh_process_after_relocation(originals, tmp_path):
    root, verified = originals
    job = prepare_job(verified, root=root)
    save_job(root / "job.json", job)
    destination = tmp_path / "other" / "nested"
    destination.parent.mkdir()
    root.rename(destination)
    assert not root.exists()
    elsewhere = tmp_path / "work"
    elsewhere.mkdir()

    # Pass the fixture identities independently of the file under test.
    controls = {
        key: (len(data), sha256(data).hexdigest()) for key, data in ORIGINALS.items()
    }
    code = """
import json
import sys
from dataclasses import replace
from pathlib import Path
import pygeoid
from pygeoid.io import _catalogue, datasets, verify_datasets
from pygeoid.io._colorado_job import load_job, prepare_job, verify_job

root = Path(sys.argv[1])
controls = json.loads(sys.argv[2])
assert Path(pygeoid.__file__).resolve() == Path(sys.argv[3])
entries = []
for entry in datasets("colorado"):
    size, digest = controls[entry.file.id]
    file = replace(entry.file, size=size, sha256=digest)
    entries.append(replace(entry, file=file))
_catalogue._DATASETS = tuple(entries)
keys = [(d.file.id, d.file.edition) for d in entries]
verified = verify_datasets(keys, root=root)
job = load_job(root / "job.json")
assert job.digest == prepare_job(verified, root=root).digest
assert list(verify_job(job, verified, root=root)) == list(controls)
assert "pygeoid.reductions" not in sys.modules
print(job.digest)
"""
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            code,
            destination,
            json.dumps(controls),
            Path(pygeoid.__file__).resolve(),
        ],
        cwd=elsewhere,
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert result.stdout.strip() == job.digest
    with pytest.raises(ValueError, match="path"):
        verify_job(job, verified, root=destination)


@pytest.mark.parametrize("index", range(4), ids=ORIGINALS)
@pytest.mark.parametrize("damage", ["missing", "same-size", "symlink"])
def test_recheck_each_original(originals, tmp_path, index, damage):
    root, verified = originals
    job = prepare_job(verified, root=root)
    saved = tmp_path / "saved"
    save_job(saved, job)
    item = verified[index]
    key = item.dataset.file.id
    original = item.path.rename(tmp_path / "outside")
    if damage == "same-size":
        item.path.write_bytes(b"!" + ORIGINALS[key][1:])
    elif damage == "symlink":
        item.path.symlink_to(original)

    # A sound declaration can still refer to a missing or altered file.
    reopened = load_job(saved)
    error = FileNotFoundError if damage == "missing" else ValueError
    with pytest.raises(error, match=key):
        verify_job(reopened, verified, root=root)
    with pytest.raises(error, match=key):
        prepare_job(verified, root=root)
    assert original.read_bytes() == ORIGINALS[key]


def test_reject_aliases_and_parent_link(originals, tmp_path):
    root, verified = originals
    job = prepare_job(verified, root=root)
    gpsbm = verified[-1]
    alias = tmp_path / "other"
    alias.write_bytes(gpsbm.path.read_bytes())
    for path in (
        alias,
        gpsbm.path.parent / ".." / gpsbm.path.parent.name / gpsbm.path.name,
    ):
        substituted = (*verified[:-1], replace(gpsbm, path=path))
        with pytest.raises(ValueError, match="colorado.gpsbm"):
            verify_job(job, substituted, root=root)
        with pytest.raises(ValueError, match="colorado.gpsbm"):
            prepare_job(substituted, root=root)

    directory = gpsbm.path.parent
    outside = directory.rename(tmp_path / "elsewhere")
    directory.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="colorado.gpsbm"):
        verify_job(job, verified, root=root)


def test_only_ordered_independent_entries(originals, tmp_path, monkeypatch):
    root, verified = originals
    job = prepare_job(verified, root=root)
    for invalid in (list(verified), job.manifest.entries, job.record()):
        with pytest.raises(TypeError, match="VerifiedDataset"):
            verify_job(job, invalid, root=root)
    for wrong in (verified[:-1], verified[::-1], (*verified, verified[0])):
        with pytest.raises(ValueError):
            prepare_job(wrong, root=root)
        with pytest.raises(ValueError):
            verify_job(job, wrong, root=root)

    path = tmp_path / "job"
    save_job(path, job)
    # The active catalogue may change after an independent resolution.
    monkeypatch.setattr(_catalogue, "_DATASETS", ())
    loaded = load_job(path)
    assert verify_job(loaded, verified, root=root)["colorado.land"] == verified[0].path


def test_untrusted_substitution_with_matching_bytes(originals, tmp_path):
    root, verified = originals
    job = prepare_job(verified, root=root)
    gpsbm = verified[-1]
    entry = gpsbm.dataset
    changed = replace(entry.file, edition="substitute")
    other = replace(entry, file=changed)
    wrong = (*verified[:-1], replace(gpsbm, dataset=other))
    with pytest.raises(ValueError, match="colorado.gpsbm"):
        prepare_job(wrong, root=root)
    with pytest.raises(ValueError):
        verify_job(job, wrong, root=root)

    record = job.record()
    record["manifest"] = DatasetManifest((*job.manifest.entries[:-1], changed))
    path = tmp_path / "substituted"
    save_record(path, record)
    altered = load_job(path)
    assert altered.digest != job.digest
    with pytest.raises(ValueError, match="colorado.gpsbm"):
        verify_job(altered, verified, root=root)


def test_rewritten_original_and_record_do_not_establish_trust(originals, tmp_path):
    root, verified = originals
    job = prepare_job(verified, root=root)
    refb = verified[2]
    replacement = ORIGINALS["colorado.refb"].replace(b"-", b"+", 1)
    refb.path.write_bytes(replacement)
    altered = replace(refb.dataset.file, sha256=sha256(replacement).hexdigest())
    files = list(job.manifest.entries)
    files[2] = altered
    data = job.record()
    data["manifest"] = DatasetManifest(files)
    path = tmp_path / "rewritten"
    save_record(path, data)

    # Even the *new* checksum matches the local file. The independent entry
    # must still prevent this declaration from being used for the old job.
    reopened = load_job(path)
    assert reopened.manifest.verify(root)["colorado.refb"] == refb.path
    with pytest.raises(ValueError, match="colorado.refb"):
        verify_job(reopened, verified, root=root)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("schema", "colorado-job/2"),
        ("operation", "execute"),
        ("software.python", ">=99"),
        ("host_path", "/unrelated"),
        ("reduction_inputs", tuple(ORIGINALS)),
        ("work_units", ("ms05", "land", "report")),
        ("land.height", "ellipsoidal h"),
        ("land.comparison", "disturbance"),
        ("ms05.height", "orthometric H"),
        ("ms05.time_scale", "UTC"),
        ("ms05.time", "floating point"),
        ("units.gravity", "Gal"),
        ("law", "closed"),
        ("height_series_order", 1),
        ("statistics.sd", "sample"),
        ("sensitivity_law", "latitude"),
        ("precision", "float32"),
        ("limits.workers", True),
        ("tolerances.gravity_atol_mgal", 0.0),
        ("tolerances.gravity_atol_mgal", 2e-8),
        ("tolerances.height_atol_m", -1),
        ("tolerances.rtol", 1e-6),
        ("outputs.report", "../report"),
    ],
)
def test_reject_incompatible_declarations(originals, tmp_path, field, value):
    root, verified = originals
    record = prepare_job(verified, root=root).record()
    parent, dot, name = field.partition(".")
    if dot:
        record[parent][name] = value
    else:
        record[parent] = value

    path = tmp_path / "bad"
    save_record(path, record)  # A valid checksum must not legitimise an invalid choice.
    with pytest.raises(ValueError):
        load_job(path)


def test_declared_roles_and_order(originals, tmp_path):
    root, verified = originals
    job = prepare_job(verified, root=root)
    files = job.manifest.entries
    extra = replace(files[0], id="extra", filename="extra")
    for name, entries in (
        ("reversed", files[::-1]),
        ("missing", files[:-1]),
        ("extra", (*files, extra)),
    ):
        data = job.record()
        data["manifest"] = DatasetManifest(entries)
        if name == "extra":
            data["catalogue"]["extra"] = data["catalogue"]["colorado.land"]
        save_record(tmp_path / name, data)
        with pytest.raises(ValueError):
            load_job(tmp_path / name)
    data = job.record()
    data["catalogue"]["colorado.refb"]["role"] = "survey"
    save_record(tmp_path / "role", data)
    with pytest.raises(ValueError, match="role"):
        load_job(tmp_path / "role")


def test_duplicate_keys_and_parent_traversal(originals, tmp_path):
    root, verified = originals
    job = prepare_job(verified, root=root)
    path = tmp_path / "saved"
    save_job(path, job)
    raw = path.read_text(encoding="utf-8")
    path.write_text(raw.replace('"law":', '"law":"closed","law":'), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        load_job(path)

    filename = job.manifest.entries[-1].filename
    record = json.loads(raw.replace(filename, "../outside"))
    del record["sha256"]
    record["sha256"] = _checksum(record)
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="relative"):
        load_job(path)
