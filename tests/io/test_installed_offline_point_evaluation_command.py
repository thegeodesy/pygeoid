import csv
import hashlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.fields import FieldSites
from thegeodesy.geometry import paired_sites
from thegeodesy.gravity import WGS84
from thegeodesy.referencing import Epoch

from pygeoid.io._evaluate_cli import main
from pygeoid.models import GlobalGravityModel


def _request(root):
    model = root / "model.gfc"
    # Degree-one zonal perturbation: at the pole P10=sqrt(3).
    model.write_text(
        "modelname Synthetic\nproduct_type gravity_field\n"
        "earth_gravity_constant 398600441800000\nradius 6378137\n"
        "max_degree 1\nerrors no\nnorm fully_normalized\n"
        "tide_system zero_tide\nend_of_head\n"
        "gfc 0 0 1 0\ngfc 1 0 0.01 0\ngfc 1 1 0 0\n",
        encoding="ascii",
    )
    sites = root / "sites.csv"
    sites.write_text("0,equator,0,0\n120,pole,90,100\n", encoding="ascii")
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    request = root / "sites.toml"
    request.write_text(
        f'''version = 1
[model]
path = "model.gfc"
sha256 = "{digest}"
max_degree = 0
[sites]
path = "sites.csv"
roles = ["longitude", "id", "latitude", "height"]
angle_unit = "deg"
height_unit = "m"
height_mode = "column"
delimiter = ","
[reference]
ellipsoid = "WGS84"
frame = "Synthetic frame"
epoch_jd = 2451545
epoch_scale = "tt"
tide_system = "zero-tide"
[output]
path = "output.csv"
quantities = ["potential", "inward", "gradient", "magnitude"]
potential_unit = "m^2/s^2"
acceleration_unit = "mGal"
''',
        encoding="ascii",
    )
    return request, model, sites, root / "output.csv"


def _results(output):
    with output.open(newline="") as stream:
        rows = list(csv.reader(stream))
    assert [v.split(" [")[0] for v in rows[0]] == [
        "id",
        "latitude",
        "longitude",
        "height",
        "potential",
        "inward",
        "gradient_x",
        "gradient_y",
        "gradient_z",
        "magnitude",
    ]
    assert [v[0] for v in rows[1:]] == ["1", "2"]
    return np.asarray([v[1:] for v in rows[1:]], dtype=float)


def test_command_matches_python_and_analytic_degree_zero(tmp_path, monkeypatch):
    request, model, sites, output = _request(tmp_path)
    original = [p.read_bytes() for p in (request, model, sites)]
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert main(["evaluate", str(request)]) == 0
    data = _results(output)
    assert data[:, :3].tolist() == [[0, 0, 0], [90, 120, 100]]
    positions = paired_sites(
        ["equator", "pole"],
        [0, 90] * u.deg,
        [0, 120] * u.deg,
        [0, 100] * u.m,
        ellipsoid=WGS84.surface,
        frame="Synthetic frame",
        epoch=Epoch(2451545, scale="tt"),
    )
    labels = FieldSites(dict(zip(("1", "2"), positions, strict=True)))
    sphere = GlobalGravityModel.from_file(model, frame="Synthetic frame")
    radii = np.array([6378137, 6378137 * (1 - WGS84.surface.flattening) + 100])
    gm = 398600441800000
    # Independent physical monopole; absolute limits allow binary64 rounding
    # at ~6e7 m²/s² and ~1e6 mGal, not model accuracy.
    np.testing.assert_allclose(data[:, 3], gm / radii, rtol=0, atol=3e-8)
    np.testing.assert_allclose(data[:, 4], gm / radii**2 * 1e5, rtol=0, atol=2e-9)
    np.testing.assert_allclose(
        data[:, 5:8],
        [[-gm / radii[0] ** 2 * 1e5, 0, 0], [0, 0, -gm / radii[1] ** 2 * 1e5]],
        rtol=0,
        atol=2e-9,
    )
    np.testing.assert_allclose(data[:, 8], data[:, 4], rtol=0, atol=2e-9)
    result = sphere.select(max_degree=0).evaluate_sites(
        labels,
        tide_system="zero-tide",
        mask=[False, False],
        pole_longitudes={"2": 120 * u.deg},
    )
    np.testing.assert_allclose(
        data[:, 3],
        result.gravitational_potential.values.nominal.m_as(u.m**2 / u.s**2),
        rtol=0,
        atol=3e-8,
    )
    assert [p.read_bytes() for p in (request, model, sites)] == original
    saved = output.read_bytes()
    assert main(["evaluate", str(request)]) == 2
    assert output.read_bytes() == saved
    assert not list(tmp_path.glob(".pygeoid-*"))
    output.unlink()
    request.write_text(request.read_text().replace("max_degree = 0", "max_degree = 1"))
    assert main(["evaluate", str(request)]) == 0
    higher = _results(output)
    delta = gm / radii[1] * 6378137 / radii[1] * np.sqrt(3) * 0.01
    assert higher[1, 3] - data[1, 3] == pytest.approx(delta, rel=0, abs=3e-8)


@pytest.mark.parametrize(
    ("before", "after", "message"),
    [
        ('tide_system = "zero-tide"', 'tide_system = "tide-free"', "tide-system"),
        ("max_degree = 0", "max_degree = 2", "Degree selection"),
        ('path = "output.csv"', 'path = "sites.csv"', "alias"),
        ('path = "output.csv"', 'path = "missing/output.csv"', "No such file"),
        ("sha256 = ", "name = ", "catalogue ID"),
    ],
)
def test_failed_request_never_publishes(tmp_path, capsys, before, after, message):
    request, model, sites, output = _request(tmp_path)
    request.write_text(request.read_text().replace(before, after))
    originals = model.read_bytes(), sites.read_bytes(), request.read_bytes()
    assert main(["evaluate", str(request)]) == 2
    assert message in capsys.readouterr().err
    assert not output.exists()
    assert (model.read_bytes(), sites.read_bytes(), request.read_bytes()) == originals
    assert not list(tmp_path.glob(".pygeoid-*"))


def test_hash_and_invalid_sites(tmp_path, capsys):
    request, model, sites, output = _request(tmp_path)
    saved = model.read_bytes()
    model.write_bytes(saved + b"\n")
    assert main(["evaluate", str(request)]) == 2
    assert "SHA-256 mismatch" in capsys.readouterr().err
    assert not output.exists()
    model.write_bytes(saved)
    sites.write_text("0,a,0,0\n0,b,91,0\n")
    assert main(["evaluate", str(request)]) == 2
    assert not output.exists()


def test_installed_console_entry(tmp_path):
    executable = Path(sys.executable).with_name("pygeoid")
    if not executable.is_file():
        pytest.skip("Install the package to exercise its console entry")
    request, _, _, output = _request(tmp_path)
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    proc = subprocess.run(
        [str(executable), "evaluate", str(request)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert _results(output).shape == (2, 9)


def test_named_verified_model_and_incomplete_write(tmp_path, monkeypatch, capsys):
    from thegeodesy.data import DatasetFile

    from pygeoid.io import _evaluate_cli
    from pygeoid.io._catalogue import Dataset

    request, model, _, output = _request(tmp_path)
    d = Dataset(
        "icgem",
        DatasetFile(
            "icgem.synthetic",
            "test",
            "test/model.gfc",
            model.stat().st_size,
            hashlib.sha256(model.read_bytes()).hexdigest(),
            "https://example.invalid/model.gfc",
        ),
        "gravity",
        "Synthetic model",
        "Synthetic",
        "Synthetic",
        "Synthetic",
        "Computed",
        "2027-01-01",
    )
    monkeypatch.setattr(_evaluate_cli, "datasets", lambda collection: (d,))
    request.write_text(
        request.read_text().replace(
            f'sha256 = "{d.file.sha256}"', 'name = "icgem.synthetic"'
        )
    )
    assert main(["evaluate", str(request)]) == 0
    output.unlink()

    def failure(stream, *args, **kwargs):
        stream.write("partial")
        raise OSError("simulated write failure")

    monkeypatch.setattr(_evaluate_cli, "_stream_point_results", failure)
    assert main(["evaluate", str(request)]) == 2
    assert "simulated write failure" in capsys.readouterr().err
    assert not output.exists() and not list(tmp_path.glob(".pygeoid-*"))


def test_dangling_destination_link_does_not_create_target(tmp_path):
    request, _, _, output = _request(tmp_path)
    target = tmp_path / "absent.csv"
    output.symlink_to(target)
    assert main(["evaluate", str(request)]) == 2
    assert output.is_symlink() and not target.exists()
