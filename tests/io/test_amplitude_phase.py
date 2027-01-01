import pytest

from pygeoid.io._amplitude_phase import _amplitude_phase


def test_ap():
    rows = [
        (1, "oap 2 1 pro 001.002 0 -0 1 2".split()),
        (2, "aap 2 1 retro 001.002 3 360 1 2".split()),
    ]
    r = _amplitude_phase(rows, errors="formal", max_degree=2)
    assert r[("oap", 2, 1, "pro", "001.002")]["phase_token"] == "-0"
    assert not r[("oap", 2, 1, "pro", "001.002")]["active_phase"]
    assert r[("aap", 2, 1, "retro", "001.002")]["phase"] == 360
    with pytest.raises(ValueError, match="Duplicate"):
        _amplitude_phase(rows + rows, errors="formal", max_degree=2)


def test_signed_phase_identity():
    tokens = "cap 2 0 retro -001.002 0 +360D0 2 3 extra".split()
    record = _amplitude_phase([(4, tokens)], errors="calibrated", max_degree=2)[
        "cap", 2, 0, "retro", "-001.002"
    ]
    assert record["raw"] == tuple(tokens) and record["location"] == 4
    assert not record["active_phase"] and record["phase_token"] == "+360D0"
    assert record["sigma"] == (2, 3) and record["errors"] == "calibrated"
