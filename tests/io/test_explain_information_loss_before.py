from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.io import read_icgem, write_icgem
from pygeoid.io._static_gfc import _classify_static_gfc, _encode_static_gfc
from pygeoid.models import GravityModel, ModelSource


def test_classification_and_identical_supported_bytes(tmp_path):
    m = GravityModel(
        name="X",
        body="Earth",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        tide_system=None,
        coefficients=Harmonics([1], [0]),
        errors={"formal": Harmonics([2], [0])},
    )
    source = ModelSource(
        "original.gz",
        "a" * 64,
        "x.gfc",
        notes=(
            "Maximum degree 0",
            "Fully normalised (ICGEM default)",
            "Tide system unknown",
            "Errors formal",
            "Selected content SHA-256 " + "b" * 64,
        ),
    )
    original = replace(m, source=source)
    classification = _classify_static_gfc(original)
    assert set(classification.representable) == {
        "gm",
        "radius",
        "normalisation",
        "body",
        "degree",
        "name",
        "coefficients",
        "formal",
        "tide_system",
    }
    assert classification.replaced_identity == (
        "source.file",
        "source.sha256",
        "source.member",
        "source.content_sha256",
    )
    assert classification.canonicalised_notes == source.notes[:-1]
    assert classification.caller_frame is None and classification.blocking == ()
    a, b = tmp_path / "a.gfc", tmp_path / "b.gfc"
    write_icgem(original, a)
    original.to_file(b, format="icgem")
    expected = (
        b"modelname X\nproduct_type gravity_field\nearth_gravity_constant 4.0\n"
        b"radius 2.0\nmax_degree 0\nerrors formal\nnorm fully_normalized\n"
        b"tide_system unknown\nend_of_head\ngfc 0 0 1.0 0.0 2.0 0.0\n"
    )
    assert a.read_bytes() == b.read_bytes() == expected
    restored = read_icgem(a)
    np.testing.assert_array_equal(
        restored.coefficients.cosine, original.coefficients.cosine
    )
    np.testing.assert_array_equal(
        restored.errors["formal"].cosine, original.errors["formal"].cosine
    )
    assert original.source is source and original.source.notes == source.notes

    bad = replace(
        original,
        frame="F",
        tide_system="unrecorded",
        source=replace(
            source,
            notes=(
                "Degree 1 omitted and set to zero by request",
                "Inactive formal sigma S(0,0) = 1",
                "Unclear coverage",
            ),
        ),
    )
    classified = _classify_static_gfc(bad)
    assert classified.caller_frame == "F"
    assert {k for k, _ in classified.blocking} == {
        "omitted_support",
        "inactive_sigma",
        "unsupported_convention",
        "unknown_metadata",
    }
    for model in (bad, replace(original, frame="F")):
        with pytest.raises(ValueError):
            write_icgem(model, a, overwrite=True)
        with pytest.raises(ValueError):
            model.to_file(b, format="icgem", overwrite=True)
    assert a.read_bytes() == b.read_bytes() == expected
    for note, category in zip(
        bad.source.notes,
        ("omitted_support", "inactive_sigma", "unknown_metadata"),
        strict=True,
    ):
        model = replace(original, source=replace(source, notes=(note,)))
        assert _classify_static_gfc(model).blocking == ((category, note),)
        out = BytesIO()
        with pytest.raises(ValueError):
            _encode_static_gfc(model, out, metadata="omit")
        assert out.getvalue() == b""
    with pytest.raises(ValueError):
        _encode_static_gfc(original, BytesIO(), metadata="reject")
