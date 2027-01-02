from decimal import Decimal
from inspect import signature
from io import BytesIO
from math import sqrt

import pytest
from thegeodesy.numerics import Harmonics

from pygeoid.io import read_icgem
from pygeoid.io._static_records import _encode_static_records
from pygeoid.models import GlobalGravityModel


def encode(header, rows, **kw):
    out = BytesIO()
    _encode_static_records(header, rows, out, **kw)
    return out.getvalue()


def parse_table(raw):
    # Independent literal token split, retaining all declared fields exactly.
    header, rows = raw.decode("ascii").split("end_of_head\n")
    return dict(line.split() for line in header.splitlines()), [
        line.split() for line in rows.splitlines()
    ]


@pytest.mark.parametrize("norm", [None, "fully_normalized", "unnormalized"])
@pytest.mark.parametrize(
    "errors,sigma",
    [
        ("no", ""),
        ("formal", " 1.25D-5 -0.0"),
        ("calibrated", " 0.00031 0.00002"),
        ("calibrated_and_formal", " 0.001 2D-6 0.003 4D-6"),
    ],
)
def test_handwritten_edited_table(tmp_path, norm, errors, sigma):
    # Degree one is not omitted; one order-zero sigma may be inactive.
    # Both positive inactive error tokens and explicit signed zeros survive.
    text = (
        "modelname Synthetic\nproduct_type gravity_field\n"
        "earth_gravity_constant 4D14\nradius 6350000.000\nmax_degree 1\n"
        f"errors {errors}\n" + (f"norm {norm}\n" if norm else "") + "end_of_head\n"
        f"gfc 0 0 1.00000000000000001 -0.0{sigma}\n"
        f"gfc 1 0 -0.0 0{sigma}\n"
        f"gfc 1 1 0.123456789012345678901 -2D-4{sigma}\n"
    ).encode()
    header, rows = parse_table(text)
    encoded = encode(dict(reversed(list(header.items()))), rows[::-1])
    assert encoded == text
    rows[-1][3] = "-0.123456789012345678902"
    edited = encode(header, rows)
    assert edited == text.replace(
        b"0.123456789012345678901", b"-0.123456789012345678902"
    )
    h, r = parse_table(edited)
    assert encode(h, r) == edited
    assert Decimal(r[-1][3]) == Decimal("-0.123456789012345678902")
    assert r[0][4] == "-0.0"
    assert ("norm" in h) == (norm is not None)
    assert "tide_system" not in h and "format" not in h
    path = tmp_path / "edited.gfc"
    path.write_bytes(edited)
    if norm != "unnormalized":
        model = read_icgem(path)
        assert model.coefficients.cosine[-1].hex() == float(r[-1][3]).hex()
        if errors == "calibrated_and_formal":
            assert model.errors["calibrated"].cosine[-1] == 0.001
            assert model.errors["formal"].cosine[-1] == 0.003
            assert "Inactive calibrated sigma S(0,0) = 2D-6" in model.source.notes
    else:
        # Record-level preservation has no dependency on the scaled packed
        # conversion that is not available in the published minimum release.
        assert h["norm"] == "unnormalized"
        if (
            not hasattr(Harmonics, "from_packed")
            or "exponents" not in signature(Harmonics.from_packed).parameters
        ):
            with pytest.raises(NotImplementedError):
                GlobalGravityModel.from_file(path)
        else:
            model = GlobalGravityModel.from_file(path)
            assert model.coefficients.cosine[-1] == pytest.approx(
                float(r[-1][3]) / sqrt(3), abs=1e-16, rel=0
            )
            if errors == "calibrated_and_formal":
                assert model.errors["calibrated"].cosine[-1] == pytest.approx(
                    0.001 / sqrt(3), abs=1e-18, rel=0
                )
                assert model.errors["formal"].cosine[-1] == pytest.approx(
                    0.003 / sqrt(3), abs=1e-18, rel=0
                )


def test_omission_requires_explicit_declaration(tmp_path):
    h = dict(
        modelname="X",
        product_type="gravity_field",
        earth_gravity_constant="4",
        radius="2",
        max_degree="1",
        errors="no",
        norm="fully_normalized",
    )
    rows = [["gfc", "0", "0", "1", "0"]]
    with pytest.raises(ValueError):
        encode(h, rows)
    abbreviated = encode(h, rows, zero_degrees=(1,))
    assert len(parse_table(abbreviated)[1]) == 1
    path = tmp_path / "omitted.gfc"
    path.write_bytes(abbreviated)
    with pytest.raises(ValueError):
        read_icgem(path)
    restored = read_icgem(path, zero_degrees=(1,))
    assert "Degree 1 omitted and set to zero by request" in restored.source.notes
    complete = rows + [["gfc", "01", "0", "0", "0"], ["gfc", "1", "1", "0", "0"]]
    assert b"gfc 1 0 0 0\n" in encode(h, complete)
    with pytest.raises(ValueError):
        encode(h, complete, zero_degrees=(1,))
    with pytest.raises(ValueError):
        encode(h, complete[:-1], zero_degrees=(1,))


def test_strict_invalid_records_and_header():
    h = dict(
        modelname="X",
        product_type="gravity_field",
        earth_gravity_constant="4",
        radius="2",
        max_degree="0",
        errors="formal",
    )
    valid = ["gfc", "0", "0", "1", "0", "0", "3"]
    for bad in (
        [valid, valid],
        [valid[:-1]],
        [valid + ["comment"]],
        [["gfct", *valid[1:]]],
        [["gfc", "0", "0", "1", "1", "0", "3"]],
        [["gfc", "0", "0", "1", "0", "-1", "3"]],
        [["gfc", "0", "0", "1e-9999", "0", "0", "3"]],
        [["gfc", "0", "0", "nan", "0", "0", "3"]],
    ):
        out = BytesIO()
        with pytest.raises(ValueError):
            _encode_static_records(h, bad, out)
        assert out.getvalue() == b""
    for changes in (
        {"norm": "unknown"},
        {"unknown": "x"},
        {"modelname": "X Y"},
        {"errors": "no"},
    ):
        out = BytesIO()
        with pytest.raises(ValueError):
            _encode_static_records(h | changes, [valid], out)
        assert not out.getvalue()
    # Source-basis records outside binary64 are preserved, not converted.
    unnormal = encode(
        h | {"norm": "unnormalized"}, [["gfc", "0", "0", "1D-9999", "-0", "0", "3"]]
    )
    assert b"1D-9999 -0 0 3" in unnormal


def test_public_model_encoder_stability(tmp_path):
    src = tmp_path / "src.gfc"
    src.write_bytes(
        b"modelname X\nproduct_type gravity_field\nearth_gravity_constant 4\n"
        b"radius 2\nmax_degree 0\nerrors no\nend_of_head\ngfc 0 0 1 -0\n"
    )
    model = GlobalGravityModel.from_file(src)
    a, b = tmp_path / "a.gfc", tmp_path / "b.gfc"
    model.to_file(a)
    GlobalGravityModel.from_file(a).to_file(b)
    assert a.read_bytes() == b.read_bytes()
    assert b"norm fully_normalized\ntide_system unknown\n" in a.read_bytes()


def test_explicit_optional_declarations():
    h = dict(
        modelname="X",
        product_type="gravity_field",
        earth_gravity_constant="4",
        radius="2",
        max_degree="0",
        errors="no",
        tide_system="mean_tide",
        format="icgem1.0",
    )
    raw = encode(h, [["gfc", "0", "0", "1", "0"]])
    assert b"tide_system mean_tide\nformat icgem1.0\nend_of_head\n" in raw
    assert b"norm " not in raw
    saved, rows = parse_table(raw)
    assert saved == h and encode(saved, rows) == raw
