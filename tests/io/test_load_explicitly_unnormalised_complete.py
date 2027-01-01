from decimal import Decimal, localcontext
from hashlib import sha256
from inspect import signature
from math import factorial
from zipfile import ZipFile

import pytest
from thegeodesy.numerics import Harmonics, harmonic_index

from pygeoid.io import read_icgem
from pygeoid.models import GravityModel

SCALED = hasattr(Harmonics, "from_packed") and (
    "exponents" in signature(Harmonics.from_packed).parameters
)


def model_bytes(n):
    rows = [
        "product_type gravity_field",
        "modelname Scaled",
        "earth_gravity_constant 4e14",
        "radius 6e6",
        "norm unnormalized",
        f"max_degree {n}",
        "errors calibrated_and_formal",
        "tide_system zero_tide",
        "end_of_head",
        "gfc 0 0 1 0 0 1D-330 0 2",
    ]
    rows.extend(
        f"gfc {i} {j} 0 0 0 0 0 0" for i in range(1, n + 1) for j in range(i + 1)
    )
    if n >= 1:
        rows[11] = "gfc 1 1 3 -3 1 2 4 5"
    if n == 40:
        rows[-1] = "gfc 40 40 1D-330 -1D-330 2D-330 0 3D-330 0"
    return ("\n".join(rows) + "\n").encode()


def test_class_loading(tmp_path):
    raw = model_bytes(40)
    path = tmp_path / "model.zip"
    with ZipFile(path, "w") as z:
        z.writestr("field", raw)
    with pytest.raises(ValueError, match="normalised"):
        read_icgem(path, member="field")
    if not SCALED:
        with pytest.raises(NotImplementedError, match="0.0.22"):
            GravityModel.from_file(path)
        return
    m = GravityModel.from_file(path, frame="F", format="ICGEM")
    assert (m.name, m.body, m.frame, m.tide_system, m.degree, m.first_degree) == (
        "Scaled",
        "Earth",
        "F",
        "zero-tide",
        40,
        0,
    )
    assert m.gm.to("m**3/s**2").magnitude == 4e14
    assert m.radius.to("m").magnitude == 6e6
    assert m.source.file == path.name
    assert m.source.member == "field"
    assert m.source.sha256 == sha256(path.read_bytes()).hexdigest()
    assert m.source.notes == (
        "Maximum degree 40",
        "Unnormalised (declared); converted to fully normalised, phase-free",
        "Tide system zero_tide",
        "Errors calibrated_and_formal",
        "Inactive calibrated sigma S(0,0) = 1D-330",
        "Inactive formal sigma S(0,0) = 2",
        f"Selected content SHA-256 {sha256(raw).hexdigest()}",
    )
    assert m.coefficients.cosine[0] == 1
    i = harmonic_index(1, 1)
    assert m.coefficients.cosine[i] == pytest.approx(3 / 3**0.5)
    assert m.coefficients.sine[i] == pytest.approx(-3 / 3**0.5)
    with localcontext() as ctx:
        ctx.prec = 60
        expected = float(Decimal("1e-330") * (Decimal(factorial(80)) / 162).sqrt())
    assert m.coefficients.cosine[-1] == pytest.approx(expected, rel=3e-14, abs=0)
    assert m.coefficients.sine[-1] == pytest.approx(-expected, rel=3e-14, abs=0)
    assert m.errors["calibrated"].cosine[-1] == pytest.approx(
        2 * expected, rel=3e-14, abs=0
    )
    assert m.errors["formal"].cosine[-1] == pytest.approx(
        3 * expected, rel=3e-14, abs=0
    )
    assert all(s.sine[0] == 0 for s in m.errors.values())
    assert m.coefficients.cosine[harmonic_index(39, 39)] == 0


@pytest.mark.skipif(not SCALED, reason="Scaled conversion unavailable")
@pytest.mark.parametrize(
    "change,match",
    [
        (lambda b: b.rsplit(b"gfc", 1)[0], "Incomplete support"),
        (lambda b: b + b"gfc 1 1 0 0 0 0 0 0\n", "Excess records"),
        (lambda b: b.replace(b"gfc 1 1", b"gfct 1 1"), "static"),
        (lambda b: b.replace(b"1D-330", b"-1D-330"), "Negative"),
        (lambda b: b.replace(b"norm unnormalized", b"norm unsupported"), "normalised"),
    ],
)
def test_invalid(tmp_path, change, match):
    p = tmp_path / "field"
    p.write_bytes(change(model_bytes(1)))
    with pytest.raises(ValueError, match=match):
        GravityModel.from_file(p)


def test_complete_only(tmp_path):
    p = tmp_path / "field"
    p.write_bytes(model_bytes(1))
    with pytest.raises(ValueError, match="complete support"):
        GravityModel.from_file(p, zero_degrees=(1,))
    with pytest.raises(ValueError, match="format hint"):
        GravityModel.from_file(p, format="other")


@pytest.mark.skipif(not SCALED, reason="Scaled conversion unavailable")
def test_preallocation_limits(tmp_path, monkeypatch):
    from pygeoid.io import _unnormalised_source as source

    p = tmp_path / "field"
    p.write_bytes(model_bytes(1))
    with monkeypatch.context() as patch:
        patch.setattr(source, "_PACKED_LIMIT", 1)
        with pytest.raises(ValueError, match="packed conversion budget"):
            GravityModel.from_file(p)
    monkeypatch.setattr(source, "_RECORD_LIMIT", 1)
    with pytest.raises(ValueError, match="retained record budget"):
        GravityModel.from_file(p)


def test_canonical_export_after_conversion(tmp_path):
    p = tmp_path / "raw.gfc"
    p.write_bytes(model_bytes(1).replace(b"1D-330 0 2", b"0 0 0"))
    if not SCALED:
        with pytest.raises(NotImplementedError):
            GravityModel.from_file(p)
        return
    model = GravityModel.from_file(p)
    out = tmp_path / "normalised.gfc"
    model.to_file(out)
    assert b"norm fully_normalized\n" in out.read_bytes()
    restored = read_icgem(out)
    for a, b in (
        (model.coefficients, restored.coefficients),
        *((model.errors[k], restored.errors[k]) for k in model.errors),
    ):
        assert a.cosine.tolist() == b.cosine.tolist()
        assert a.sine.tolist() == b.sine.tolist()
    p.write_bytes(model_bytes(1))
    with pytest.raises(ValueError, match="inactive_sigma"):
        GravityModel.from_file(p).to_file(tmp_path / "lossy.gfc")
