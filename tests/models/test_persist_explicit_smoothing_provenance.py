import json
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from pygeoid import u
from pygeoid.models._filter_history import SmoothingHistory, SmoothingStage


def _gaussian(identity, width, definition="6sigma", radius=None, convention="v1"):
    return SmoothingStage.gaussian(
        identity,
        width=width,
        definition=definition,
        radius=radius,
        convention=convention,
    )


def test_gaussian_declarations_and_reload():
    a = _gaussian("angular", 6 * u.deg)
    assert a.sigma_rad == pytest.approx(0.017453292519943295, abs=2e-17, rel=0)
    history = SmoothingHistory().append(a)
    equivalent = (
        _gaussian("arcminutes", 360 * u.arcmin),
        _gaussian("variance", 1 * u.deg**2, "variance"),
        _gaussian("metric", (6 * u.deg).m_as(u.rad) * 6000 * u.km, radius=6000 * u.km),
    )
    for stage in equivalent:
        with pytest.raises(ValueError, match="Repeated"):
            history.append(stage)
    reloaded = SmoothingHistory.from_records(json.loads(json.dumps(history.records())))
    assert reloaded == history
    with pytest.raises(ValueError, match="Repeated"):
        reloaded.append(equivalent[1])
    alternate = _gaussian("other convention", 6 * u.deg, convention="v2")
    assert history.append(alternate).stages == (a, alternate)
    with pytest.raises(FrozenInstanceError):
        a.identity = "changed"


def test_distinct_radius_and_signed_degree_transfer():
    a = _gaussian("metric", 600 * u.km, radius=6000 * u.km)
    b = _gaussian("other radius", 700 * u.km, radius=7000 * u.km)
    first = SmoothingHistory().append(a)
    h = first.append(b)
    assert a.sigma_rad == pytest.approx(b.sigma_rad, abs=2e-17, rel=0)
    assert [x.radius_m for x in h.stages] == [6e6, 7e6]
    equivalent = _gaussian("same radius", 600000 * u.m, radius=6e6 * u.m)
    with pytest.raises(ValueError, match="Repeated"):
        h.append(equivalent)
    c = SmoothingStage.degree_transfer(
        "signed", degrees=[0, 1], factors=[1, -0.5], convention="v1"
    )
    final = h.append(c)
    restored = SmoothingHistory.from_records(json.loads(json.dumps(final.records())))
    assert final == restored
    assert [s.identity for s in restored.stages] == ["metric", "other radius", "signed"]
    assert first.stages == (a,)
    for identity, factors in (("signed", [1, 0.5]), ("other", [1, -0.5])):
        with pytest.raises(ValueError, match="Repeated"):
            restored.append(
                SmoothingStage.degree_transfer(
                    identity, degrees=[0, 1], factors=factors, convention="v1"
                )
            )
    changed = list(restored.records())
    changed[0]["sigma_rad"] += 0.1
    with pytest.raises(ValueError, match="signature"):
        SmoothingHistory.from_records(changed)


def test_invalid_declarations():
    for width, definition in (
        (1 * u.m, "6sigma"),
        (-1 * u.rad, "6sigma"),
        (1 * u.rad, "variance"),
    ):
        with pytest.raises((ValueError, TypeError, AttributeError)):
            _gaussian("bad", width, definition)
    with pytest.raises(ValueError):
        SmoothingStage.degree_transfer(
            "bad", degrees=[0, 2], factors=[1, 1], convention="v1"
        )


@pytest.mark.parametrize(
    "width",
    [np.float32(0.3) * u.rad, np.float32(0.2) * u.deg, np.longdouble("0.3") * u.rad],
)
def test_width_reloads_at_declared_precision(width):
    history = SmoothingHistory().append(_gaussian("single", width))
    assert (
        SmoothingHistory.from_records(json.loads(json.dumps(history.records())))
        == history
    )


@pytest.mark.parametrize(
    "change",
    [{"sigma_rad": True}, {"degrees": ""}, {"declaration": (True, "radian", "6sigma")}],
)
def test_malformed_persisted_gaussian(change):
    stage = _gaussian("test", 1 * u.rad if "declaration" in change else 6 * u.rad)
    (record,) = SmoothingHistory().append(stage).records()
    with pytest.raises(ValueError):
        SmoothingHistory.from_records([record | change])
