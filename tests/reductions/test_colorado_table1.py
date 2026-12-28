"""Offline checks for the Colorado comparison, including an opt-in local run."""

import json
import os
import runpy
import sys
from dataclasses import replace
from hashlib import sha256
from math import sqrt
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose

from pygeoid.io import _catalogue, datasets

SCRIPT = Path(__file__).resolve().parents[2] / "examples" / "colorado_table1.py"
EXAMPLE = runpy.run_path(str(SCRIPT))


def test_population_sd_and_uncentred_rms():
    stats = EXAMPLE["_statistics"](np.array([-3.0, 1.0, 5.0]))
    assert stats == pytest.approx(
        dict(mean=1, sd=sqrt(32 / 3), rms=sqrt(35 / 3), minimum=-3, maximum=5)
    )


def test_offline_by_default(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), str(tmp_path)])
    monkeypatch.setitem(sys.modules, "pooch", None)
    with pytest.raises(FileNotFoundError, match="colorado.land"):
        EXAMPLE["main"]()
    assert not list(tmp_path.iterdir())


def test_synthetic_comparison_through_both_readers(tmp_path, monkeypatch, capsys):
    inputs = {
        "colorado.land": b"38 255 6000 978150 0005 9999\n38 255 6000 978140 0005 1984\n",
        "colorado.ms05": (
            b"block,line,time(YYYYMMDDHHMMSS.SSS),lat(deg),lon(deg),h(m),g (mGal)\n"
            b"MS05,111,20160901010203000,38,-105,6000,978150\n"
        ),
    }
    selected = []
    for entry in datasets("colorado"):
        if entry.file.id in inputs:
            payload = inputs[entry.file.id]
            f = replace(
                entry.file, size=len(payload), sha256=sha256(payload).hexdigest()
            )
            path = tmp_path / f.filename
            path.parent.mkdir(parents=True)
            path.write_bytes(payload)
            selected.append(replace(entry, file=f))
    monkeypatch.setattr(_catalogue, "_DATASETS", tuple(selected))
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), str(tmp_path)])

    assert EXAMPLE["main"]() == 1
    report = json.loads(capsys.readouterr().out)
    assert not report["matches_expected_comparison"]
    land, flight = report["results"]["land"], report["results"]["flight"]
    assert land["counts"] == {"observations": 2, "surveys": 1, "unknown_years": 1}
    assert flight["counts"] == {"observations": 1, "lines": 1}
    assert land["comparison"] == "orthometric-proxy"
    assert flight["comparison"] == "disturbance"
    assert land["original"]["sha256"] == sha256(inputs["colorado.land"]).hexdigest()
    # Independent GRS80 values at 38 degrees, 6 km. The tolerance allows
    # a few binary64 round-off steps when subtracting 10^6 mGal.
    for key, normal in (
        ("gravity_mgal", 978143.9211276714),
        ("closed_mgal", 978143.8915074778),
    ):
        assert_allclose(land[key]["mean"], 978145 - normal, atol=2e-9, rtol=0)
        assert_allclose(flight[key]["mean"], 978150 - normal, atol=2e-9, rtol=0)
        assert land[key]["sd"] == 5
    assert "land.gravity_mgal.mean" in report["differences"]


def test_accept_only_the_expected_comparison(monkeypatch):
    def columns(*values):
        return dict(
            zip(("mean", "sd", "rms", "minimum", "maximum"), values, strict=True)
        )

    results = {
        "land": {
            "counts": dict(observations=59303, surveys=137, unknown_years=32042),
            "gravity_mgal": columns(5.254, 38.172, 38.532, -165.679, 211.938),
            "height_m": columns(2124.302, 577.340, 2201.359, 950.4, 4399.2),
            "closed_mgal": columns(5.266, 38.174, 38.536, -165.668, 211.960),
        },
        "flight": {
            "counts": dict(observations=283716, lines=56),
            "gravity_mgal": columns(5.666, 28.997, 29.545, -45.628, 123.54784),
            "height_m": columns(6186.231, 695.018, 6225.151, 5208.768, 7905.590),
            "closed_mgal": columns(5.697, 28.997, 29.551, -45.596, 123.576),
        },
    }
    compare = EXAMPLE["_compare"]
    report = compare(results)
    assert report["matches_expected_comparison"]
    assert report["differences"] == {
        "land.height_m.mean": {"rounded": 2124, "published": 2134},
        "flight.height_m.maximum": {"rounded": 7906, "published": 7905},
    }

    for name, kind, key, changed in [
        ("land", "height_m", "mean", 2134),
        ("flight", "height_m", "maximum", 7909),
        ("flight", "counts", "observations", 283715),
        ("land", "counts", "surveys", 136),
        ("land", "counts", "unknown_years", 32041),
        ("flight", "counts", "lines", 55),
        ("flight", "gravity_mgal", "maximum", 123.55001),
        ("land", "closed_mgal", "maximum", 211.94),
    ]:
        original = results[name][kind][key]
        results[name][kind][key] = changed
        assert not compare(results)["matches_expected_comparison"]
        results[name][kind][key] = original

    land = EXAMPLE["PUBLISHED"]["land"]
    monkeypatch.setitem(land, "height_m", (9999, *land["height_m"][1:]))
    assert not compare(results)["matches_expected_comparison"]


@pytest.mark.skipif(
    not os.getenv("PYGEOID_COLORADO_ROOT"), reason="Supply a local NGS cache"
)
def test_verified_observations():
    report = EXAMPLE["compare_table"](Path(os.environ["PYGEOID_COLORADO_ROOT"]))
    assert report["matches_expected_comparison"]
    assert report["differences"] == {
        "land.height_m.mean": {"rounded": 2124, "published": 2134},
        "flight.height_m.maximum": {"rounded": 7906, "published": 7905},
    }
    # Independent direct parsing and extended-precision Somigliana and
    # latitude series. Sum with compensated arithmetic. Allow the last
    # printed decimal here and binary64 subtraction at 10^6 mGal.
    controls = {
        "land": (
            [5.254362893, 38.172207700, 38.532139443, -165.679284442, 211.938251365],
            [2124.302356879, 577.339975871, 2201.359114543, 950.4, 4399.2],
        ),
        "flight": (
            [5.665631397, 28.996913185, 29.545225560, -45.628398560, 123.547842679],
            [6186.231466932, 695.018036811, 6225.151390444, 5208.768, 7905.59],
        ),
    }
    for name, (gravity, height) in controls.items():
        result = report["results"][name]
        for key, expected in (("gravity_mgal", gravity), ("height_m", height)):
            actual = [result[key][k] for k in EXAMPLE["COLUMNS"]]
            assert_allclose(actual, expected, atol=2e-9, rtol=0)
