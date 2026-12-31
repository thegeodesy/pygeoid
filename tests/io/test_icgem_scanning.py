from io import BytesIO

import pytest

from pygeoid.io import read_icgem
from pygeoid.io._coefficient_probe import _probe_coefficients

HEADER = (
    b"modelname discarded\r\n"
    b"begin_of_head\r\n"
    b"modelname X\r\n"
    b"product_type gravity_field\r\n"
    b"earth_gravity_constant 1D14\r\n"
    b"radius 6D6\r\n"
    b"max_degree 0\r\n"
    b"errors no\r\n"
    b"end_of_head\r\n"
)


def test_scan(tmp_path):
    raw = HEADER + b"\r\ncomment gfc 0 0\r\ngfc\xa000\t0 1D0 0 trailing"
    assert _probe_coefficients(BytesIO(raw), byte_limit=len(raw) + 1) == "icgem"
    p = tmp_path / "x"
    p.write_bytes(raw)
    model = read_icgem(p)
    assert model.coefficients.cosine.tolist() == [1]
    assert model.tide_system is None
    assert "Fully normalised (ICGEM default)" in model.source.notes


@pytest.mark.parametrize(
    "record,token", [(b"gfc 0 0 1D-9999 0", 4), (b"gfc 0 X 1 0", 3), (b"gfc 0 0 1", 5)]
)
def test_positions(tmp_path, record, token):
    p = tmp_path / "x"
    p.write_bytes(HEADER + b"\r\n" + record)
    with pytest.raises(ValueError, match=f"Line 11, .*token {token}"):
        read_icgem(p)


@pytest.mark.parametrize(
    "layout,width",
    [("no", 0), ("formal", 2), ("calibrated", 2), ("calibrated_and_formal", 4)],
)
def test_layouts_and_implicit_marker(tmp_path, layout, width):
    header = HEADER.split(b"begin_of_head\r\n", 1)[1].replace(
        b"errors no", b"errors " + layout.encode()
    )
    data = header + b"gfc 0 0 -2D-1 0" + b" 1 0" * (width // 2)
    assert _probe_coefficients(BytesIO(data), byte_limit=len(data) + 1) == "icgem"
    p = tmp_path / "data"
    p.write_bytes(data)
    model = read_icgem(p)
    assert model.coefficients.cosine.tolist() == [-0.2]
    assert len(model.errors) == width // 2


def test_row_diagnostics(tmp_path):
    p = tmp_path / "data"
    p.write_bytes(HEADER + b"gfc 0 0 0 1")
    with pytest.raises(ValueError, match="Line 10, token 5"):
        read_icgem(p)
    p.write_bytes(HEADER.replace(b"errors no", b"errors formal") + b"gfc 0 0 1 0 -1 0")
    with pytest.raises(ValueError, match="Line 10, token 6"):
        read_icgem(p)
    p.write_bytes(HEADER + b"gfc 0 0 1 0\ngfc 0 0 1D-9999 0")
    with pytest.raises(ValueError, match="Line 11, tokens 2–3: Duplicate"):
        read_icgem(p)


@pytest.mark.parametrize(
    "field, replacement, line, column",
    [
        (b"1D14", b"NaN", 5, 24),
        (b"6D6", b"-1", 6, 8),
        (b"max_degree 0", b"max_degree 2191", 7, 12),
        (b"errors no", b"errors wrong", 8, 8),
    ],
)
def test_header_value_location(tmp_path, field, replacement, line, column):
    p = tmp_path / "x"
    p.write_bytes(HEADER.replace(field, replacement) + b"gfc 0 0 1 0")
    with pytest.raises(ValueError, match=f"Line {line}, token 2, column {column}"):
        read_icgem(p)
