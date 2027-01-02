"""Exercise version-one offline point requests across entry paths and relocation."""

import hashlib
import os
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

from pygeoid.io._evaluate_cli import main

# WGS84 equatorial radius; an exactly representable squared-radius GM makes
# the intended potential and acceleration exactly representable in SI.
A = 6378137
GM = A**2
HEADER = (
    b"id,latitude [degree],longitude [degree],height [meter],"
    b"magnitude [meter / second ** 2],potential [meter ** 2 / second ** 2],"
    b"inward [meter / second ** 2]\n"
)
ROWS = f"{A},repeat,90,0\n\n0,001,0,0\n{3 * A},repeat,-180,0\n".encode()
REORDERED = f"{3 * A},repeat,-180,0\n\n{A},repeat,90,0\n0,001,0,0\n".encode()
EXPECTED = HEADER + (
    b"1,0.0,90.0,6378137.0,0.25,3189068.5,0.25\n"
    b"3,0.0,0.0,0.0,1.0,6378137.0,1.0\n"
    b"4,0.0,-180.0,19134411.0,0.0625,1594534.25,0.0625\n"
)
EXPECTED_REORDERED = HEADER + (
    b"1,0.0,-180.0,19134411.0,0.0625,1594534.25,0.0625\n"
    b"3,0.0,90.0,6378137.0,0.25,3189068.5,0.25\n"
    b"4,0.0,0.0,0.0,1.0,6378137.0,1.0\n"
)
EXPECTED_SECOND = HEADER + (
    b"1,0.0,90.0,6378137.0,0.5,6378137.0,0.5\n"
    b"3,0.0,0.0,0.0,2.0,12756274.0,2.0\n"
    b"4,0.0,-180.0,19134411.0,0.125,3189068.5,0.125\n"
)


def _model(gm=GM):
    return (
        f"modelname Synthetic\nproduct_type gravity_field\n"
        f"earth_gravity_constant {gm}\nradius {A}\n"
        "max_degree 0\nerrors no\nnorm fully_normalized\n"
        "tide_system zero_tide\nend_of_head\ngfc 0 0 1 0\n"
    ).encode("ascii")


def _request(tmp_path, *, archive=False):
    data = tmp_path / "job" / "data"
    requests = tmp_path / "job" / "requests"
    out = tmp_path / "job" / "out"
    cwd = tmp_path / "elsewhere" / "run"
    for path in (data, requests, out, cwd):
        path.mkdir(parents=True)
    model = data / ("models.zip" if archive else "model.gfc")
    if archive:
        with ZipFile(model, "w") as z:
            z.writestr("first.gfc", _model())
            z.writestr("second.gfc", _model(2 * GM))
    else:
        model.write_bytes(_model())
    sites = data / "sites.csv"
    sites.write_bytes(ROWS)
    request = requests / "sites.toml"
    request.write_text(
        f'''version = 1
[model]
path = "../data/{model.name}"
sha256 = "{hashlib.sha256(model.read_bytes()).hexdigest()}"
max_degree = 0
[sites]
path = "../data/sites.csv"
roles = ["height", "id", "longitude", "latitude"]
angle_unit = "deg"
height_unit = "m"
height_mode = "column"
delimiter = ","
duplicate_ids = "allow"
[reference]
ellipsoid = "WGS84"
frame = "Synthetic"
epoch_jd = 2451545
epoch_scale = "tt"
tide_system = "zero-tide"
[output]
path = "../out/result.csv"
quantities = ["magnitude", "potential", "inward"]
potential_unit = "m^2/s^2"
acceleration_unit = "m/s^2"
''',
        encoding="ascii",
    )
    # If file paths are resolved against the execution directory rather
    # than the config parent, these decoys would be used instead.
    decoys = (
        cwd.parent / "data" / model.name,
        cwd.parent / "data" / "sites.csv",
        cwd.parent / "out" / "result.csv",
    )
    for path in decoys:
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"not a request input or output\n")
    return request, model, sites, out / "result.csv", cwd, decoys


def _run(mode, request, cwd, monkeypatch, capsys):
    relative = os.path.relpath(request, cwd)
    assert not Path(relative).is_absolute()
    if mode == "direct":
        monkeypatch.chdir(cwd)
        status = main(["evaluate", relative])
        captured = capsys.readouterr()
        return status, captured.out, captured.err
    executable = Path(sys.executable).with_name("pygeoid")
    if not executable.is_file():
        pytest.skip("Install the package to exercise its console entry")
    env = os.environ.copy()
    # Execute the installed wheel, not the source checkout via PYTHONPATH.
    env.pop("PYTHONPATH", None)
    process = subprocess.run(
        [str(executable), "evaluate", relative],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    return process.returncode, process.stdout, process.stderr


def _unchanged(originals, output):
    assert {p: p.read_bytes() for p in originals} == originals
    assert not list(output.parent.glob(".pygeoid-*"))


@pytest.mark.parametrize("mode", ["direct", "installed"])
def test_relative_request_reordered_duplicate_labels(
    tmp_path, monkeypatch, capsys, mode
):
    request, model, sites, output, cwd, decoys = _request(tmp_path)
    originals = {p: p.read_bytes() for p in (request, model, sites, *decoys)}
    assert _run(mode, request, cwd, monkeypatch, capsys) == (0, "", "")
    # The test is exact, not a comparison of rounded values: cardinal
    # equatorial sites have radii a, 2a and 4a, giving exact dyadic SI
    # accelerations for GM=a². Labels are physical source line IDs.
    assert output.read_bytes() == EXPECTED
    _unchanged(originals, output)
    existing = output.stat()
    code, stdout, stderr = _run(mode, request, cwd, monkeypatch, capsys)
    assert code == 2 and stdout == "" and "Output already exists" in stderr
    assert output.read_bytes() == EXPECTED and output.stat().st_ino == existing.st_ino
    _unchanged(originals, output)

    output.unlink()
    sites.write_bytes(REORDERED)
    originals[sites] = REORDERED
    assert _run(mode, request, cwd, monkeypatch, capsys) == (0, "", "")
    assert output.read_bytes() == EXPECTED_REORDERED
    _unchanged(originals, output)

    # Duplicate labels need explicit allow; changing only that policy must
    # reject the reordered table and must not publish a new file.
    output.unlink()
    request.write_text(request.read_text().replace('"allow"', '"reject"'))
    originals[request] = request.read_bytes()
    code, stdout, stderr = _run(mode, request, cwd, monkeypatch, capsys)
    assert code == 2 and stdout == "" and "Duplicate identifier at line" in stderr
    assert not output.exists()
    _unchanged(originals, output)


@pytest.mark.parametrize("mode", ["direct", "installed"])
def test_ambiguous_archive_and_exact_member(tmp_path, monkeypatch, capsys, mode):
    request, model, sites, output, cwd, decoys = _request(tmp_path, archive=True)
    originals = {p: p.read_bytes() for p in (request, model, sites, *decoys)}
    code, stdout, stderr = _run(mode, request, cwd, monkeypatch, capsys)
    assert code == 2 and stdout == "" and "unique non-directory ZIP member" in stderr
    assert not output.exists()
    _unchanged(originals, output)

    # Pin the second member explicitly. The configuration still pins the
    # SHA-256 of the original container; there is no implicit extraction.
    request.write_text(
        request.read_text().replace(
            "max_degree = 0", 'member = "second.gfc"\nmax_degree = 0'
        )
    )
    originals[request] = request.read_bytes()
    assert _run(mode, request, cwd, monkeypatch, capsys) == (0, "", "")
    assert output.read_bytes() == EXPECTED_SECOND
    _unchanged(originals, output)
    assert sorted(p.name for p in model.parent.iterdir()) == ["models.zip", "sites.csv"]


@pytest.mark.parametrize("mode", ["direct", "installed"])
@pytest.mark.parametrize("link", ["hard", "symbolic"])
def test_existing_output_alias_to_input(tmp_path, monkeypatch, capsys, mode, link):
    request, model, sites, output, cwd, decoys = _request(tmp_path)
    originals = {p: p.read_bytes() for p in (request, model, sites, *decoys)}
    if link == "hard":
        os.link(sites, output)
    else:
        output.symlink_to(sites)
    before = output.lstat()
    code, stdout, stderr = _run(mode, request, cwd, monkeypatch, capsys)
    assert code == 2 and stdout == "" and "alias" in stderr
    assert output.lstat().st_ino == before.st_ino and output.samefile(sites)
    assert output.is_symlink() == (link == "symbolic")
    assert output.read_bytes() == originals[sites]
    _unchanged(originals, output)
