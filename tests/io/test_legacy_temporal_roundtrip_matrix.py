from io import BytesIO

import pytest

from pygeoid.io._record_index import _record_index
from pygeoid.io._temporal_output import _encode_temporal_gfc
from pygeoid.io._temporal_source import _temporal_source

# Hand-written ICGEM 1.0 fields: C/S, errors (calibrated before formal),
# then a date for gfct or a period for asin/acos. Dot and trnd have no tail.
# Distinct sigmas on each row allow swapped columns to be detected.
NO = """
gfc 0 0 1D0 -0.0
gfct 02 01 -2D-4 3d-4 20200229
dot 2 1 4D-6 -5d-6
trnd 2 1 4D-6 -5d-6
asin 2 1 6D-7 -7d-7 5D-1
acos 2 1 -8D-7 9d-7 5D-1
asin 2 1 0.0 -0.0 1d0
acos 2 1 1D-8 -2d-8 1d0
"""

SINGLE = """
gfc 0 0 1D0 -0.0 0 0
gfct 02 01 -2D-4 3d-4 1D-9 2d-9 20200229
dot 2 1 4D-6 -5d-6 3D-9 4d-9
trnd 2 1 4D-6 -5d-6 3D-9 4d-9
asin 2 1 6D-7 -7d-7 5D-9 6d-9 5D-1
acos 2 1 -8D-7 9d-7 7D-9 8d-9 5D-1
asin 2 1 0.0 -0.0 9D-9 1d-8 1d0
acos 2 1 1D-8 -2d-8 2D-8 3d-8 1d0
"""

BOTH = """
gfc 0 0 1D0 -0.0 0 0 0 0
gfct 02 01 -2D-4 3d-4 1D-9 2d-9 11D-9 12d-9 20200229
dot 2 1 4D-6 -5d-6 3D-9 4d-9 13D-9 14d-9
trnd 2 1 4D-6 -5d-6 3D-9 4d-9 13D-9 14d-9
asin 2 1 6D-7 -7d-7 5D-9 6d-9 15D-9 16d-9 5D-1
acos 2 1 -8D-7 9d-7 7D-9 8d-9 17D-9 18d-9 5D-1
asin 2 1 0.0 -0.0 9D-9 1d-8 19D-9 20d-9 1d0
acos 2 1 1D-8 -2d-8 2D-8 3d-8 21D-9 22d-9 1d0
"""

LAYOUTS = [
    ("no", NO, 5, {}),
    ("formal", SINGLE, 7, {"formal": (1e-9, 2e-9)}),
    ("calibrated", SINGLE, 7, {"calibrated": (1e-9, 2e-9)}),
    (
        "calibrated_and_formal",
        BOTH,
        9,
        {"calibrated": (1e-9, 2e-9), "formal": (11e-9, 12e-9)},
    ),
]
LIMITS = dict(source_limit=4096, content_limit=4096, line_limit=256, index_limit=4096)


def _inspect(path):
    with _record_index(path, **LIMITS) as index:
        header, static, temporal, opaque = _temporal_source(index)
        assert not opaque
        group = temporal[2, 1]
        records = [(static[0, 0][0], static[0, 0][1])]
        records.extend((term["location"], term["raw"]) for term in group.values())
        return header, static, temporal, sorted(records)


@pytest.mark.parametrize("errors,fixture,width,base_errors", LAYOUTS)
@pytest.mark.parametrize("family", ["dot", "periodic"])
@pytest.mark.parametrize("optional", [False, True])
def test_legacy_roundtrip(
    tmp_path, errors, fixture, width, base_errors, family, optional
):
    static, base, dot, trend, *periodic = fixture.strip().splitlines()
    # Deliberately non-sorted row order: identity must not be canonicalised
    # to the grouped representation (dot aliases trnd when parsed).
    rows = (
        [dot, static, base]
        if family == "dot"
        else [periodic[3], trend, static, base, *periodic[:3]]
    )
    # Hand-written source header in noncanonical order. Optional declarations
    # are either explicit or absent, and must not be introduced by the writer.
    original = (
        "format icgem1.0\n"
        f"errors {errors}\n"
        "radius 2D0\nmax_degree 2\n"
        "product_type gravity_field\n"
        "earth_gravity_constant 4D0\nmodelname Synthetic\n"
    )
    options = "norm fully_normalized\ntide_system tide_free\n" if optional else ""
    source = tmp_path / "source.gfc"
    source.write_text(
        original
        + options
        + "end_of_head\n"
        + "".join("  " + row.replace(" ", "\t") + "\n" for row in rows),
        encoding="ascii",
    )
    header, statics, temporals, records = _inspect(source)
    stream = BytesIO()
    _encode_temporal_gfc(
        {key.decode("ascii"): value for key, value in header.items()},
        [raw for _, raw in records],
        stream,
    )
    # Independent byte oracle: canonical header order, one space between
    # fields, exact D/d lexemes and original row order.
    expected = (
        "modelname Synthetic\nproduct_type gravity_field\n"
        "earth_gravity_constant 4D0\nradius 2D0\nmax_degree 2\n"
        f"errors {errors}\n"
        + options
        + "format icgem1.0\nend_of_head\n"
        + "\n".join(rows)
        + "\n"
    ).encode("ascii")
    assert stream.getvalue() == expected

    output = tmp_path / "output.gfc"
    output.write_bytes(stream.getvalue())
    after_header, after_static, after_temporal, after_records = _inspect(output)
    assert after_header == header
    assert set(after_static) == set(statics) == {(0, 0)}
    assert set(after_temporal) == set(temporals) == {(2, 1)}
    assert after_records == records
    group = after_temporal[2, 1]
    assert group["gfct", None]["errors"] == base_errors
    assert group["gfct", None]["date"].raw == "20200229"
    assert (group["gfct", None]["C"], group["gfct", None]["S"]) == (-2e-4, 3e-4)
    assert group["trnd", None]["kind"] == ("dot" if family == "dot" else "trnd")
    expected_identities = {("gfct", None), ("trnd", None)}
    if family == "periodic":
        expected_identities |= {
            ("asin", 0.5),
            ("acos", 0.5),
            ("asin", 1.0),
            ("acos", 1.0),
        }
    assert set(group) == expected_identities
    for (_, raw), row in zip(after_records, rows, strict=True):
        assert raw == tuple(row.split())
        assert len(raw) == width + int(raw[0] in ("gfct", "asin", "acos"))
        if raw[0] == "gfct":
            assert raw[width] == "20200229"
        if raw[0] in ("asin", "acos"):
            assert raw[width] in ("5D-1", "1d0")


@pytest.mark.parametrize("errors,fixture", [(row[0], row[1]) for row in LAYOUTS])
def test_invalid_legacy_mixtures_and_ragged_rows(errors, fixture):
    static, base, dot, trend, sine, cosine, *_ = fixture.strip().splitlines()
    header = dict(
        modelname="Synthetic",
        product_type="gravity_field",
        earth_gravity_constant="4D0",
        radius="2D0",
        max_degree="2",
        errors=errors,
        format="icgem1.0",
    )
    invalid = [
        [base, dot, trend],  # same decoded identity
        [base, dot, sine],
        [base, dot, cosine],
        [trend, sine],  # absent base
        [base, sine, sine.replace("5D-1", "0.5")],  # equal numeric period
        [base, trend + " 20200301"],  # a date is not a trend field
        [base, cosine + " 20200301"],
    ]
    # Every family, including static, rejects missing required fields and
    # extra fields at the writer boundary, not just the underlying reader.
    for row in (static, base, dot, trend, sine, cosine):
        fields = row.split()
        invalid.extend(
            (
                [base, " ".join(fields[:-1])]
                if row != base
                else [" ".join(fields[:-1])],
                [base, row + " 99"] if row != base else [row + " 99"],
            )
        )
    for rows in invalid:
        stream = BytesIO()
        with pytest.raises(ValueError):
            _encode_temporal_gfc(header, [row.split() for row in rows], stream)
        assert stream.getvalue() == b""


def test_implicit_legacy_source_requires_explicit_output_format(tmp_path):
    source = tmp_path / "implicit.gfc"
    prefix = (
        "modelname Synthetic\nproduct_type gravity_field\n"
        "earth_gravity_constant 4D0\nradius 2D0\nmax_degree 2\nerrors no\n"
    )
    rows = "gfc 0 0 1D0 0\ngfct 2 1 2D-4 0 20200229\ndot 2 1 3D-6 0\n"
    source.write_text(prefix + "end_of_head\n" + rows, encoding="ascii")
    header, _, terms, records = _inspect(source)
    assert b"format" not in header
    assert terms[2, 1]["trnd", None]["kind"] == "dot"
    fields = [raw for _, raw in records]
    declarations = {key.decode("ascii"): value for key, value in header.items()}
    stream = BytesIO()
    with pytest.raises(ValueError):
        _encode_temporal_gfc(declarations, fields, stream)
    assert stream.getvalue() == b""
    _encode_temporal_gfc(declarations | {"format": "icgem1.0"}, fields, stream)
    assert stream.getvalue() == (
        prefix + "format icgem1.0\nend_of_head\n" + rows
    ).encode("ascii")
