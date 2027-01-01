from io import BytesIO

import pytest

from pygeoid.io._temporal_output import _encode_temporal_gfc

HEADER = dict(
    modelname="M",
    product_type="gravity_field",
    earth_gravity_constant="4D0",
    radius="2.0",
    max_degree="1",
    errors="calibrated_and_formal",
    norm="fully_normalized",
    tide_system="zero_tide",
    format="icgem2.0",
)


def write(header, rows):
    stream = BytesIO()
    _encode_temporal_gfc(header, [row.split() for row in rows], stream)
    return stream.getvalue()


def test_temporal_stream():
    static = "gfc 0 0 1 0 0 0 0 0"
    base = "gfct 1 0 -2D-4 0 1 0 2 0 20200229.0000 20200229.0001"
    term = "asin 1 0 0.5 0 1 0 2 0 20200229.0000 20200229.0001 0.25"
    later = "gfct 1 0 4 0 1 0 2 0 20200229.0001 20200301.0000"
    sector = "gfc 1 1 3 4 1 2 3 4"
    raws = [static, base, term, later, sector]
    expected = (
        b"modelname M\nproduct_type gravity_field\nearth_gravity_constant 4D0\n"
        b"radius 2.0\nmax_degree 1\nerrors calibrated_and_formal\n"
        b"norm fully_normalized\n"
        b"tide_system zero_tide\nformat icgem2.0\nend_of_head\n"
        b"gfc 0 0 1 0 0 0 0 0\n"
        b"gfct 1 0 -2D-4 0 1 0 2 0 20200229.0000 20200229.0001\n"
        b"asin 1 0 0.5 0 1 0 2 0 20200229.0000 20200229.0001 0.25\n"
        b"gfct 1 0 4 0 1 0 2 0 20200229.0001 20200301.0000\n"
        b"gfc 1 1 3 4 1 2 3 4\n"
    )
    assert write(HEADER, raws) == expected
    for invalid in (
        [static, term, sector],
        [static, base, term[:-4] + "0", sector],
        [static, base, later.replace("20200229.0001", "20200229.0000"), sector],
        [static, base, "gfc 1 0 1 0 0 0 0 0", sector],
        [static, base, sector, sector],
    ):
        with pytest.raises(ValueError):
            write(HEADER, invalid)
    for header in (
        HEADER | {"errors": "no"},
        HEADER | {"format": "icgem1.0"},
        HEADER | {"max_degree": "0"},
    ):
        with pytest.raises(ValueError):
            write(header, raws)
    with pytest.raises(ValueError):
        write({k: v for k, v in HEADER.items() if k != "format"}, raws)


def test_legacy_stream():
    header = HEADER | {"format": "icgem1.0", "errors": "no", "max_degree": "0"}
    rows = ["gfct 0 0 1 0 20200229", "dot 0 0 -2D-6 0"]
    result = write(header, rows)
    assert result.endswith(
        b"format icgem1.0\nend_of_head\ngfct 0 0 1 0 20200229\ndot 0 0 -2D-6 0\n"
    )
    with pytest.raises(ValueError):
        write(header, rows + ["asin 0 0 1 0 1"])
    with pytest.raises(ValueError):
        write(header, ["gfct 0 0 1 0 20200229.0000"])
