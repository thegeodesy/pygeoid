"""Distinct static C/S error columns after record and model edits."""

from dataclasses import replace
from decimal import Decimal
from io import BytesIO

import numpy as np
import pytest
from thegeodesy.numerics import Harmonics

from pygeoid.io import read_icgem
from pygeoid.io._static_records import _encode_static_records
from pygeoid.models import GlobalGravityModel

HEADER = dict(
    modelname="Distinct",
    product_type="gravity_field",
    earth_gravity_constant="4D14",
    radius="6D6",
    max_degree="2",
    errors="calibrated_and_formal",
    norm="fully_normalized",
    tide_system="zero_tide",
)
# Degree 1 is absent, while degree 2 includes an explicitly observed zero.
# Each active sigma column has a different value, and each row differs.
ROWS = [
    "gfc 2 2 -2D-3 3D-3 11D-6 12D-6 13D-6 14D-6",
    "gfc 0 0 1D0 -0 1D-6 0 2D-6 0",
    "gfc 2 1 0 -3D-4 21D-6 22D-6 23D-6 24D-6",
    "gfc 2 0 0 0 31D-6 0 33D-6 0",
]


def encode(rows, *, zero_degrees=()):
    out = BytesIO()
    _encode_static_records(HEADER, rows, out, zero_degrees=zero_degrees)
    return out.getvalue()


def body(data):
    # Independent positional interpretation: columns 3 and 4 are C/S;
    # 5/6 calibrated C/S; 7/8 formal C/S. No production parser used.
    return [
        line.split()
        for line in data.decode("ascii").split("end_of_head\n")[1].splitlines()
    ]


def numbers(row):
    assert len(row) == 9
    return tuple(Decimal(token.replace("D", "E")) for token in row[3:])


def test_distinct_edited_record_columns_with_absent_degree(tmp_path):
    original = [row.split() for row in ROWS]
    edited = [row[:] for row in original]
    # Edit coefficient and each of its four independent sigma columns.
    edited[0][3:] = ["-4D-3", "0", "41D-6", "42D-6", "43D-6", "44D-6"]
    edited[2][7] = "-0.0"
    raw = encode(edited, zero_degrees=(1,))
    table = body(raw)
    assert table == [edited[1], edited[3], edited[2], edited[0]]
    assert [row[:3] for row in table] == [
        ["gfc", "0", "0"],
        ["gfc", "2", "0"],
        ["gfc", "2", "1"],
        ["gfc", "2", "2"],
    ]
    assert numbers(table[-1]) == tuple(
        map(Decimal, ("-.004", "0", ".000041", ".000042", ".000043", ".000044"))
    )
    assert table[2][7] == "-0.0" and table[1][3:5] == ["0", "0"]
    assert original[0] == ROWS[0].split()
    path = tmp_path / "edited.gfc"
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="Incomplete"):
        read_icgem(path)
    model = read_icgem(path, zero_degrees=(1,))
    assert "Degree 1 omitted and set to zero by request" in model.source.notes
    np.testing.assert_array_equal(
        model.errors["calibrated"].cosine, [1e-6, 0, 0, 31e-6, 21e-6, 41e-6]
    )
    np.testing.assert_array_equal(
        model.errors["calibrated"].sine, [0, 0, 0, 0, 22e-6, 42e-6]
    )
    np.testing.assert_array_equal(
        model.errors["formal"].cosine, [2e-6, 0, 0, 33e-6, 0, 43e-6]
    )
    np.testing.assert_array_equal(
        model.errors["formal"].sine, [0, 0, 0, 0, 24e-6, 44e-6]
    )
    # A decoded model's zero placeholders are not proof of observed degree
    # support; the model-level writer must refuse to silently fill the gap.
    output = tmp_path / "blocked.gfc"
    with pytest.raises(ValueError, match="omitted_support"):
        model.to_file(output)
    assert not output.exists()


def test_edited_complete_model_does_not_use_error_mapping_order(tmp_path):
    complete = [
        *[row.split() for row in ROWS],
        "gfc 1 0 0 0 51D-6 0 53D-6 0".split(),
        "gfc 1 1 0 0 61D-6 62D-6 63D-6 64D-6".split(),
    ]
    source = tmp_path / "complete.gfc"
    source.write_bytes(encode(complete))
    model = GlobalGravityModel.from_file(source)
    # Reverse mapping insertion order and modify all four active sigmas
    # at one packed coefficient; other rows retain their values.
    calibrated = model.errors["calibrated"]
    formal = model.errors["formal"]

    def changed(errors, c, s):
        cosine, sine = errors.cosine.copy(), errors.sine.copy()
        cosine[-1], sine[-1] = c, s
        return Harmonics(cosine, sine)

    edited = replace(
        model,
        errors={
            "formal": changed(formal, 0.125, 0.25),
            "calibrated": changed(calibrated, 0.03125, 0.0625),
        },
    )
    path = tmp_path / "model-edit.gfc"
    edited.to_file(path)
    assert "errors calibrated_and_formal\n" in path.read_text()
    table = body(path.read_bytes())
    final = table[-1]
    assert final[:3] == ["gfc", "2", "2"]
    assert numbers(final) == tuple(
        map(Decimal, ("-.002", ".003", ".03125", ".0625", ".125", ".25"))
    )
    assert numbers(table[2]) == tuple(
        map(Decimal, ("0", "0", ".000061", ".000062", ".000063", ".000064"))
    )
    reopened = read_icgem(path)
    for kind in ("calibrated", "formal"):
        np.testing.assert_array_equal(
            reopened.errors[kind].cosine, edited.errors[kind].cosine
        )
        np.testing.assert_array_equal(
            reopened.errors[kind].sine, edited.errors[kind].sine
        )
    assert model.errors["formal"].cosine[-1] == 13e-6
    assert source.read_bytes() == encode(complete)


@pytest.mark.parametrize("position", [5, 6, 7, 8])
def test_each_negative_sigma_position_refused(position):
    rows = [row.split() for row in ROWS]
    rows[0][position] = "-1D-6"
    out = BytesIO()
    with pytest.raises(ValueError, match="standard error"):
        _encode_static_records(HEADER, rows, out, zero_degrees=(1,))
    assert out.getvalue() == b""
