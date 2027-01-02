"""Reject input aliases at both request parsing and point-command publication."""

import hashlib
import os
from pathlib import Path

import pytest

from pygeoid.io import _evaluate_cli
from pygeoid.io._site_config import _read_site_config


def _fixture(tmp_path):
    inputs = tmp_path / "job" / "inputs"
    requests = tmp_path / "job" / "requests"
    results = tmp_path / "job" / "results"
    elsewhere = tmp_path / "elsewhere"
    for directory in (inputs, requests, results, elsewhere):
        directory.mkdir(parents=True)
    radius = 6378137
    model = inputs / "field.gfc"
    model.write_text(
        "format icgem1.0\nmodelname Synthetic\nproduct_type gravity_field\n"
        f"earth_gravity_constant {radius**2}\nradius {radius}\n"
        "max_degree 0\nerrors no\nnorm fully_normalized\ntide_system zero_tide\n"
        "end_of_head\ngfc 0 0 1 0\n",
        encoding="ascii",
    )
    points = inputs / "points.csv"
    points.write_bytes(b"0,0,0\n")
    request = requests / "request.toml"
    request.write_text(
        f'''version = 1
[model]
path = "../inputs/field.gfc"
sha256 = "{hashlib.sha256(model.read_bytes()).hexdigest()}"
max_degree = 0
[sites]
path = "../inputs/points.csv"
roles = ["longitude", "latitude", "height"]
angle_unit = "deg"
height_unit = "m"
height_mode = "column"
delimiter = ","
[reference]
ellipsoid = "WGS84"
frame = "Synthetic"
epoch_jd = 2451545
epoch_scale = "tt"
tide_system = "zero-tide"
[output]
path = "../results/field.gfc"
quantities = ["potential", "inward"]
potential_unit = "m^2/s^2"
acceleration_unit = "m/s^2"
''',
        encoding="ascii",
    )
    # Same basename as the model but a distinct physical destination.
    return request, model, points, results / "field.gfc", elsewhere


def _snapshot(paths):
    return {
        p: (p.read_bytes(), p.lstat().st_dev, p.lstat().st_ino, p.is_symlink())
        for p in paths
    }


def _assert_unchanged(originals, root):
    assert _snapshot(originals) == originals
    assert not list(root.rglob(".pygeoid-*"))


def test_same_basename_is_not_an_alias(tmp_path, monkeypatch):
    request, model, points, output, elsewhere = _fixture(tmp_path)
    originals = _snapshot((request, model, points))
    monkeypatch.chdir(elsewhere)
    relative = Path(os.path.relpath(request, elsewhere))
    assert _read_site_config(relative).destination == output
    assert _evaluate_cli.main(["evaluate", str(relative)]) == 0
    # At the WGS84 equator, h=0, r=a and GM=a². Potential GM/r=a
    # (m²/s²), inward GM/r²=1 (m/s²), both exactly representable.
    assert output.read_bytes().splitlines()[-1] == b"1,0.0,0.0,0.0,6378137.0,1.0"
    _assert_unchanged(originals, tmp_path)


# The existing point-command replay covers direct/installed invocation with
# symlink and hard-link aliases to points. Its config tests also check
# simple path equality. Add model and request links, and nontrivial relative
# spellings of all three input types rather than duplicating those cases.
@pytest.mark.parametrize(
    ("source", "kind"),
    [
        ("request", "relative"),
        ("model", "relative"),
        ("points", "relative"),
        ("request", "symlink"),
        ("request", "hardlink"),
        ("model", "symlink"),
        ("model", "hardlink"),
    ],
)
def test_parser_and_command_reject_alias(tmp_path, monkeypatch, capsys, source, kind):
    request, model, points, output, elsewhere = _fixture(tmp_path)
    target = {"request": request, "model": model, "points": points}[source]
    if kind == "relative":
        spelling = "../results/../" + target.parent.name + "/./" + target.name
        request.write_text(
            request.read_text().replace(
                'path = "../results/field.gfc"', f'path = "{spelling}"'
            ),
            encoding="ascii",
        )
        alias = request.parent / spelling
        assert alias != target and alias.samefile(target)
    else:
        if kind == "symlink":
            output.symlink_to(os.path.relpath(target, output.parent))
        else:
            output.hardlink_to(target)
        alias = output
        assert alias.samefile(target)
    originals = _snapshot((request, model, points, alias))
    alias_link = os.readlink(alias) if alias.is_symlink() else None
    monkeypatch.chdir(elsewhere)
    relative = Path(os.path.relpath(request, elsewhere))
    with pytest.raises(ValueError, match="alias"):
        _read_site_config(relative)
    _assert_unchanged(originals, tmp_path)
    assert _evaluate_cli.main(["evaluate", str(relative)]) == 2
    captured = capsys.readouterr()
    assert captured.out == "" and "alias" in captured.err
    _assert_unchanged(originals, tmp_path)
    assert alias.samefile(target)
    if alias_link is not None:
        assert os.readlink(alias) == alias_link
    if kind == "relative":
        assert not output.exists()


@pytest.mark.parametrize("source", ["points", "request", "model"])
@pytest.mark.parametrize("kind", ["symlink", "hardlink"])
def test_recheck_alias_created_during_output(
    tmp_path, monkeypatch, capsys, source, kind
):
    request, model, points, output, elsewhere = _fixture(tmp_path)
    target = {"request": request, "model": model, "points": points}[source]
    originals = _snapshot((request, model, points))
    stream_results = _evaluate_cli._stream_point_results
    link_snapshot = None

    def write_then_link(*args, **kwargs):
        nonlocal link_snapshot
        stream_results(*args, **kwargs)
        # Simulate an alias introduced after the command's preliminary
        # destination check but before it atomically publishes the file.
        assert not output.exists()
        if kind == "symlink":
            output.symlink_to(os.path.relpath(target, output.parent))
        else:
            output.hardlink_to(target)
        link_snapshot = _snapshot((output,))

    monkeypatch.setattr(_evaluate_cli, "_stream_point_results", write_then_link)
    monkeypatch.chdir(elsewhere)
    relative = Path(os.path.relpath(request, elsewhere))
    assert _evaluate_cli.main(["evaluate", str(relative)]) == 2
    captured = capsys.readouterr()
    assert captured.out == "" and "alias" in captured.err
    assert link_snapshot is not None
    _assert_unchanged(originals | link_snapshot, tmp_path)
    assert output.samefile(target) and output.is_symlink() == (kind == "symlink")
