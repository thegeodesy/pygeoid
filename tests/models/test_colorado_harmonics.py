"""Installed examples using pinned inputs or small offline editions."""

import json
import os
import runpy
import sys
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from pygeoid.io import _catalogue, _refb, datasets

SCRIPT = Path(__file__).resolve().parents[2] / "examples" / "colorado_harmonics.py"
EXAMPLE = runpy.run_path(str(SCRIPT))


def test_offline_by_default(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), str(tmp_path)])
    monkeypatch.setitem(sys.modules, "pooch", None)
    with pytest.raises(FileNotFoundError, match="colorado.ms05"):
        EXAMPLE["main"]()
    assert not list(tmp_path.iterdir())


def test_analytic_flight(tmp_path, monkeypatch, capsys):
    zero = "0.000000000000D+00"
    c20 = "-0.100000000000D-05"
    s21 = "0.200000000000D-05"
    rows = "".join(
        f"{n} {m} {c20 if (n, m) == (2, 0) else zero} {s21 if (n, m) == (2, 1) else zero}\n"
        for n in range(3)
        for m in range(n + 1)
    )
    inputs = {
        "colorado.ms05": (
            "block,line,time(YYYYMMDDHHMMSS.SSS),lat(deg),lon(deg),h(m),g (mGal)\n"
            "MS05,111,20160901010203000,0,0,6000,978150\n"
            "MS05,111,20160901010204000,30,-90,6500,978150\n"
            "MS05,111,20160901010205000,0,6,7000,978150\n"
        ),
        "icgem.egm96": (
            "modelname simple\nproduct_type gravity_field\n"
            "earth_gravity_constant 4e14\nradius 6378137\n"
            "max_degree 2\nerrors no\ntide_system tide_free\nend_of_head\n"
            "gfc 0 0 1 0\ngfc 2 0 0 0\ngfc 2 1 0 0\ngfc 2 2 0 0\n"
        ),
        "colorado.refb": rows,
    }

    entries = []
    for item in datasets():
        if item.file.id in inputs:
            raw = inputs[item.file.id].encode("ascii")
            file = replace(item.file, size=len(raw), sha256=sha256(raw).hexdigest())
            path = tmp_path / file.filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
            entries.append(replace(item, file=file))
    monkeypatch.setattr(_catalogue, "_DATASETS", tuple(entries))
    monkeypatch.setattr(_refb, "_DEGREE", 2)
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), str(tmp_path)])
    EXAMPLE["main"]()
    report = json.loads(capsys.readouterr().out)
    assert report["centrifugal"] == "excluded"
    assert report["egm96"]["tide_system"] == "tide-free"
    assert report["refb"]["tide_system"] is None
    assert report["refb"]["frame"] is None
    assert report["refb"]["degrees"] == [2, 2]
    # At 30 degrees north, 90 west, both the geodetic to geocentric
    # conversion and the sign of the order-one sine coefficient matter.
    e2 = 0.006694380022903416
    h = np.array([6000.0, 6500.0, 7000.0])
    sin_lat = np.array([0.0, 0.5, 0.0])
    n = 6378137 / np.sqrt(1 - e2 * sin_lat**2)
    rho = (n + h) * np.sqrt(1 - sin_lat**2)
    z = (n * (1 - e2) + h) * sin_lat
    r = np.hypot(rho, z)
    p20 = np.sqrt(5) * (3 * (z / r) ** 2 - 1) / 2
    p21 = np.sqrt(15) * z * rho / r**2
    v = 398600500000000.0 / r * (6378137 / r) ** 2 * (-1e-6 * p20 - 2e-6 * p21)
    # Exact monopole and degree-two signals with radial factors 1 and 3.
    for name, potential, factor in [("egm96", 4e14 / r, 1), ("refb", v, 3)]:
        np.testing.assert_allclose(
            report[name]["potential_m2_s2"], potential, rtol=3e-15
        )
        np.testing.assert_allclose(
            report[name]["inward_m_s2"], factor * potential / r, rtol=4e-15
        )


@pytest.mark.skipif(
    not os.getenv("PYGEOID_HARMONIC_ROOT"),
    reason="Supply locally verified MS05, EGM96 and RefB files",
)
def test_full_flight_site_controls():
    report = EXAMPLE["evaluate_flight_sites"](Path(os.environ["PYGEOID_HARMONIC_ROOT"]))
    assert report["sites"] == [
        "103/20170823150118400",
        "114/20151114033137000",
        "502/20170302194053000",
    ]
    assert report["egm96"]["degrees"] == [0, 360]
    assert report["refb"]["degrees"] == [2, 2190]

    # Independent extended-precision Clenshaw sums by order on the raw
    # tables, using the GRS80 eccentricity for the nominal flight geometry.
    # Multiply each potential term by (n+1)/r for the inward acceleration.
    # Bounds allow rounding in the coordinate conversion and summation.
    for key, potential, inward, dv, dg in [
        (
            "egm96",
            [62516992.797467238, 62500116.070158556, 62502970.374004680],
            [9.804998217397715, 9.799569769781749, 9.800004954651393],
            2e-7,
            8e-14,
        ),
        (
            "refb",
            [-4872.434479093429, -3448.249619454902, -5460.474562633299],
            [-0.001472741782926958, -0.001407367951012336, -0.002316171646568418],
            2e-9,
            3e-15,
        ),
    ]:
        np.testing.assert_allclose(
            report[key]["potential_m2_s2"], potential, atol=dv, rtol=0
        )
        np.testing.assert_allclose(report[key]["inward_m_s2"], inward, atol=dg, rtol=0)
