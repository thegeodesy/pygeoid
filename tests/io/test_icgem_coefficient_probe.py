from io import BytesIO

import pytest

from pygeoid.io._coefficient_probe import _probe_coefficients

HEAD = (
    b"product_type gravity_field\nmodelname X\nearth_gravity_constant 16\n"
    b"radius 2\nmax_degree 0\nerrors no\nend_of_head\n"
)


class Count(BytesIO):
    def __init__(self, data):
        super().__init__(data)
        self.total = 0

    def readline(self, size=-1):
        assert size >= 0
        result = super().readline(size)
        self.total += len(result)
        return result


@pytest.mark.parametrize(
    "data,want",
    [
        (HEAD, "icgem"),
        (HEAD.replace(b" ", b"\xa0"), "icgem"),
        (HEAD.replace(b" ", b"\x85"), "icgem"),
        (HEAD.replace(b"\n", b"\r\n"), "icgem"),
        (b"radius 999\nbegin_of_head\n" + HEAD, "icgem"),
        (HEAD.replace(b"end_of_head", b"format icgem1.0\nend_of_head"), "icgem"),
        (
            HEAD.replace(b"end_of_head", b"format icgem2.0\nend_of_head")
            + b"gfc malformed",
            "icgem",
        ),
        (HEAD.replace(b"gravity_field", b"ocean_tides"), "unsupported-product"),
        (b"note product_type gravity_field\n", "unrelated"),
        (HEAD.replace(b"radius ", b"radiusX "), "unrelated"),
        (HEAD.replace(b"radius 2", b"radius 2\nradius 3"), "unrelated"),
        (HEAD.replace(b"end_of_head\n", b"end_of_head"), "icgem"),
        (b"", "unrelated"),
    ],
)
def test_content(data, want):
    s = Count(b"prefix" + data)
    s.seek(6)
    assert _probe_coefficients(s, byte_limit=1000) == want
    assert s.tell() == 6 and s.total <= 1000


def test_bounds_and_hint():
    s = Count(b"x" * 1000000)
    assert _probe_coefficients(s, byte_limit=64) == "inconclusive"
    assert s.total == 64 and s.tell() == 0
    assert _probe_coefficients(s, byte_limit=1, format_hint="ICGEM") == "icgem"
    assert s.total == 64
    with pytest.raises(ValueError):
        _probe_coefficients(s, byte_limit=1, format_hint="json")
    with pytest.raises(ValueError):
        _probe_coefficients(s, byte_limit=0)
    assert s.tell() == 0


def test_exact_budget_boundary():
    s = Count(HEAD)
    assert _probe_coefficients(s, byte_limit=len(HEAD) - 1) == "inconclusive"
    assert _probe_coefficients(s, byte_limit=len(HEAD)) == "icgem"
