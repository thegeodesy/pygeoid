from dataclasses import replace
from hashlib import sha256
from importlib.metadata import version
from math import sqrt
from zipfile import ZipFile

import pytest

from pygeoid.io._static_roundtrip import _static_roundtrip
from pygeoid.models import GlobalGravityModel


def _header(*, norm=None, errors="no", degree=1):
    return (
        b"modelname Tiny\nproduct_type gravity_field\n"
        b"earth_gravity_constant 4.000D0\nradius 2.000D0\n"
        + f"max_degree {degree}\nerrors {errors}\n".encode()
        + (b"" if norm is None else f"norm {norm}\n".encode())
        + b"tide_system zero_tide\nend_of_head\n"
    )


def _row(result, term, family="coefficients", channel="C"):
    return next(
        r
        for r in result["rows"]
        if (r["term"], r["family"], r["channel"]) == (term, family, channel)
    )


def test_decoder_rounding_comments_and_two_error_families(tmp_path):
    raw = (
        b"Citation \xe9\r\n"
        + _header(errors="calibrated_and_formal").replace(
            b"radius 2.000D0", b"radius 2.000D0 source radius"
        )
        + b"gfc 0 0 1.00000000000000000001 -0D0 1E-4 0 2E-4 0\n"
        + b"gfc 1 0 3D-2 0 0 0 0 0\n"
        + b"gfc 1 1 0 -2D-2 5D-4 7D-4 6D-4 8D-4 source tail"
    )
    archive = tmp_path / "original.zip"
    with ZipFile(archive, "w") as file:
        file.writestr("model.gfc", raw)
        file.writestr("other.txt", "not a coefficient model")
    original_bytes = archive.read_bytes()
    model = GlobalGravityModel.from_file(archive, member="model.gfc")
    output = tmp_path / "canonical.gfc"
    model.to_file(output)
    result = _static_roundtrip(
        archive,
        output,
        source_member="model.gfc",
        support=[(1, 1), (0, 0), (1, 0)],
    )
    assert result["metadata_changes"] == ()
    assert result["source_identity"] == (
        sha256(original_bytes).hexdigest(),
        sha256(raw).hexdigest(),
        "model.gfc",
    )
    assert result["source_normalisation"] is None
    assert result["canonical_normalisation"] == "fully_normalized"
    assert (
        result["source_error_families"]
        == result["canonical_error_families"]
        == ("calibrated", "formal")
    )
    rounded = _row(result, (0, 0))
    assert rounded["status"] == "rounded-decimal"
    assert rounded["source"] == ("1.00000000000000000001", 1.0, False)
    assert rounded["absolute_difference"] == 0
    zero = _row(result, (0, 0), channel="S")
    assert zero["source"][2] and zero["canonical"][2]
    assert zero["status"] == "lexeme-changed"
    assert _row(result, (1, 1), "formal", "S")["source"][1] == 8e-4
    assert _row(result, (1, 1), "calibrated", "S")["source"][1] == 7e-4
    assert all(r["absolute_difference"] == 0 for r in result["rows"])
    assert {comment[-1] for comment in result["lost_comments"]} == {
        b"Citation \xe9",
        b"source radius",
        b"source tail",
    }
    assert result["added_comments"] == ()
    assert archive.read_bytes() == original_bytes
    assert result["support"] == ((1, 1), (0, 0), (1, 0))
    # A separate valid output with a lost error family and changed coefficient.
    changed = tmp_path / "changed.gfc"
    replace(model, errors={"formal": model.errors["formal"]}).to_file(changed)
    text = changed.read_text().replace("gfc 1 1 0.0", "gfc 1 1 0.00001")
    changed.write_text(text)
    loss = _static_roundtrip(
        archive, changed, source_member="model.gfc", support=[(1, 1)]
    )
    assert loss["canonical_error_families"] == ("formal",)
    assert _row(loss, (1, 1), "calibrated")["status"] == "error-family-changed"
    assert _row(loss, (1, 1))["status"] == "decoded-value-changed"
    assert _row(loss, (1, 1))["absolute_difference"] == 1e-5


def test_missing_declaration_is_not_a_zero_or_inactive_error(tmp_path):
    source = tmp_path / "source.gfc"
    source.write_bytes(_header(errors="formal") + b"gfc 0 0 1 0 1e-4 7e-4\n")
    out = tmp_path / "canonical.gfc"
    out.write_bytes(
        _header(norm="fully_normalized", errors="formal")
        + b"gfc 0 0 1 0 1e-4 0\ngfc 1 0 0 0 0 0\ngfc 1 1 0 0 0 0\n"
    )
    with pytest.raises(ValueError, match="Incomplete"):
        _static_roundtrip(source, out, support=[(1, 0)])
    decoded = GlobalGravityModel.from_file(source, zero_degrees=(1,))
    with pytest.raises(ValueError, match="omitted_support|inactive_sigma"):
        decoded.to_file(tmp_path / "blocked.gfc")
    result = _static_roundtrip(
        source, out, support=[(0, 0), (1, 0)], source_zero_degrees=(1,)
    )
    missing = _row(result, (1, 0))
    assert missing["coverage"] == ("declared-omitted", "present")
    assert missing["source"] is None
    assert missing["canonical"] == ("0", 0.0, True)
    assert missing["status"] == "support-changed"
    inactive = _row(result, (0, 0), "formal", "S")
    assert inactive["source"] == ("7e-4", 0.0, False)
    assert inactive["canonical"] == ("0", 0.0, True)
    assert inactive["status"] == "inactive-error-changed"
    # Reverse support change is distinct from a rounded value, too.
    # Construct an explicitly normalised, incomplete adverse output instead.
    incomplete = tmp_path / "incomplete.gfc"
    incomplete.write_bytes(
        _header(norm="fully_normalized", errors="formal") + b"gfc 0 0 1 0 1e-4 0\n"
    )
    reverse = _static_roundtrip(
        out, incomplete, support=[(1, 1)], canonical_zero_degrees=(1,)
    )
    assert _row(reverse, (1, 1))["coverage"] == ("present", "declared-omitted")


def test_unnormalised_source_has_distinct_basis(tmp_path):
    raw = tmp_path / "unnormalised"
    raw.write_bytes(
        _header(norm="unnormalized") + b"gfc 0 0 1 0\ngfc 1 0 0.03 0\ngfc 1 1 0.06 0\n"
    )
    out = tmp_path / "canonical.gfc"
    if version("thegeodesy") == "0.0.20":
        # Minimum release does not implement scaled packed conversion.
        out.write_bytes(
            _header(norm="fully_normalized")
            + b"gfc 0 0 1 0\ngfc 1 0 0 0\ngfc 1 1 0 0\n"
        )
        with pytest.raises(NotImplementedError, match="0.0.22"):
            _static_roundtrip(raw, out, support=[(1, 0)])
        return
    model = GlobalGravityModel.from_file(raw)
    model.to_file(out)
    result = _static_roundtrip(raw, out, support=[(1, 0), (1, 1)])
    assert result["source_normalisation"] == "unnormalized"
    assert _row(result, (1, 0))["status"] == "normalisation-converted"
    converted = _row(result, (1, 0))
    assert converted["source"][1] == pytest.approx(0.03 / sqrt(3), abs=3e-18, rel=0)
    assert converted["absolute_difference"] == 0


def test_invalid_declared_support_and_output(tmp_path):
    source = tmp_path / "source.gfc"
    source.write_bytes(_header(norm="fully_normalized", degree=0) + b"gfc 0 0 1 0\n")
    for support in ([], [(0, 0), (0, 0)], [(True, 0)], [(1, 2)], [(1, 0)], {(0, 0)}):
        with pytest.raises(ValueError):
            _static_roundtrip(source, source, support=support)
    with pytest.raises(ValueError, match="budget"):
        _static_roundtrip(source, source, support=[(0, 0)], size_limit=8)
    noncanonical = tmp_path / "default.gfc"
    noncanonical.write_bytes(_header(degree=0) + b"gfc 0 0 1 0\n")
    with pytest.raises(ValueError, match="Canonical output"):
        _static_roundtrip(source, noncanonical, support=[(0, 0)])


def test_comment_content_distinct_from_line_framing(tmp_path):
    source = tmp_path / "a.gfc"
    canonical = tmp_path / "b.gfc"
    raw = _header(norm="fully_normalized", degree=0) + b"gfc 0 0 1 0 comment\n"
    source.write_bytes(raw.replace(b"\n", b"\r\n"))
    canonical.write_bytes(raw)
    result = _static_roundtrip(source, canonical, support=[(0, 0)])
    assert result["source_identity"] != result["canonical_identity"]
    assert result["source_comments"][0][-1].endswith(b"\r\n")
    assert result["canonical_comments"][0][-1].endswith(b"\n")
    assert result["lost_comments"] == result["added_comments"] == ()


def test_reject_unrepresentable_difference(tmp_path):
    h = _header(norm="fully_normalized", degree=0)
    source = tmp_path / "source.gfc"
    target = tmp_path / "target.gfc"
    source.write_bytes(h + b"gfc 0 0 1e308 0\n")
    target.write_bytes(h + b"gfc 0 0 -1e308 0\n")
    with pytest.raises(ValueError, match="difference"):
        _static_roundtrip(source, target, support=[(0, 0)])
