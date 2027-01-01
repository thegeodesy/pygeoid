import pytest

from pygeoid.io._constituent_output import _constituent_output
from pygeoid.io._constituent_pairs import _constituent_pairs


def test_encode():
    raw = "ocs 2 1 retro -001.234 -0.0 1.234567890123456789 0 2D-5".split()
    line = _constituent_output(raw, errors="formal", max_degree=2)
    assert line == "ocs 2 1 retro -001.234 -0.0 1.234567890123456789 0 2D-5\n"
    assert _constituent_pairs([(0, line.split())], errors="formal", max_degree=2)[
        ("ocs", 2, 1, "retro", "-001.234")
    ]["sigma"] == (0, 2e-5)
    assert (
        _constituent_output(["lovnr", "2", "-0.2"], errors="no", max_degree=2)
        == "lovnr 2 -0.2\n"
    )
    with pytest.raises(ValueError):
        _constituent_output(
            ["oap", *raw[1:5], "-1", *raw[6:]], errors="formal", max_degree=2
        )


@pytest.mark.parametrize("degree", [False, True, 0.5, float("nan")])
def test_love_degree_guard(degree):
    with pytest.raises(ValueError):
        _constituent_output(["lovnr", "0", "-0.2"], errors="no", max_degree=degree)


@pytest.mark.parametrize("kind", ["oap", "aap", "cap"])
def test_amplitude_phase_output(kind):
    line = f"{kind} 2 1 retro -001.002 0 000.010 2e-6 3e-6"
    assert (
        _constituent_output(line.split(), errors="formal", max_degree=2) == line + "\n"
    )
