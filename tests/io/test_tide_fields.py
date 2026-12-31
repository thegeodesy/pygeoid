import pytest

from pygeoid.io._tide_fields import _tide_fields


@pytest.mark.parametrize("key", ["ocs", "acs", "ccs", "oap", "aap", "cap"])
@pytest.mark.parametrize("direction", ["pro", "retro"])
@pytest.mark.parametrize("errors", ["no", "formal", "calibrated"])
def test_layout(key, direction, errors):
    tokens = [key, "002", "00", direction, "-135.0650", "-1D-4", "0"]
    expected = dict(degree="002", order="00", direction=direction, doodson="-135.0650")
    a, b = ("C", "S") if key in ("ocs", "acs", "ccs") else ("A", "P")
    expected.update({a: "-1D-4", b: "0"})
    if errors != "no":
        tokens += ["1", "2"]
        expected.update({f"sigma_{a}": "1", f"sigma_{b}": "2"})
    assert _tide_fields(tokens, errors=errors) == expected


def test_invalid():
    assert _tide_fields(["lovnr", "00", "0"], errors="formal") == dict(
        degree="00", love_number="0"
    )
    with pytest.raises(ValueError, match="direction"):
        _tide_fields("ocs 2 1 forward +135.655 1 2".split(), errors="no")
    with pytest.raises(ValueError, match="layout"):
        _tide_fields(
            "ocs 2 1 pro +135.655 1 2 3 4 5 6".split(), errors="calibrated_and_formal"
        )
    with pytest.raises(ValueError, match="count"):
        _tide_fields("ocs 2 1 pro +135.655 1 2 3 4 5 6".split(), errors="formal")
