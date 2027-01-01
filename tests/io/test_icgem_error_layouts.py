from hashlib import sha256

import numpy as np
import pytest
from thegeodesy import u

from pygeoid.io import read_icgem


def header(errors, version):
    parts = [
        "modelname X",
        "product_type gravity_field",
        "earth_gravity_constant 4D14",
        "radius 6D6",
        "max_degree 2",
        f"errors {errors}",
    ]
    if version:
        parts += [f"format {version}", "norm fully_normalized", "tide_system zero_tide"]
    return "\n".join(parts) + "\nend_of_head\n"


@pytest.mark.parametrize("version", [None, "icgem1.0", "icgem2.0"])
@pytest.mark.parametrize(
    "layout,names",
    [
        ("no", ()),
        ("formal", ("formal",)),
        ("calibrated", ("calibrated",)),
        ("calibrated_and_formal", ("calibrated", "formal")),
    ],
)
def test_tables(tmp_path, version, layout, names):
    rows = [
        (2, 2, "-4D-3", "5D-3"),
        (0, 0, "-0", "-0"),
        (2, 0, "2D-3", "0"),
        (2, 1, "0", "-3D-3"),
    ]
    errors = [
        ("1", "2", "3", "4"),
        ("0", "7", "0", "8"),
        ("5", "6", "9", "10"),
        ("11", "12", "13", "14"),
    ]
    text = header(layout, version) + "\n".join(
        " ".join([f"gfc {n} {m}", c, s, *err[: 2 * len(names)], "trailing 999"])
        for (n, m, c, s), err in zip(rows, errors, strict=True)
    )
    p = tmp_path / "model.gfc"
    p.write_text(text)
    model = read_icgem(p, zero_degrees=(1,))
    assert model.gm.m_as(u.m**3 / u.s**2) == 4e14 and model.radius.m_as(u.m) == 6e6
    assert set(model.errors) == set(names)
    np.testing.assert_array_equal(
        model.coefficients.cosine, [-0.0, 0, 0, 0.002, 0, -0.004]
    )
    np.testing.assert_array_equal(
        model.coefficients.sine, [-0.0, 0, 0, 0, -0.003, 0.005]
    )
    assert np.signbit(model.coefficients.cosine[0])
    assert model.source.sha256 == sha256(p.read_bytes()).hexdigest()
    assert "Degree 1 omitted and set to zero by request" in model.source.notes
    assert model.tide_system == ("zero-tide" if version else None)
    assert (
        "Fully normalised (declared)" if version else "Fully normalised (ICGEM default)"
    ) in model.source.notes
    for i, name in enumerate(names):
        cs = [0, 0, 0, 5, 11, 1] if i == 0 else [0, 0, 0, 9, 13, 3]
        ss = [0, 0, 0, 0, 12, 2] if i == 0 else [0, 0, 0, 0, 14, 4]
        np.testing.assert_array_equal(model.errors[name].cosine, cs)
        np.testing.assert_array_equal(model.errors[name].sine, ss)
        assert f"Inactive {name} sigma S(0,0) = {7 + i}" in model.source.notes


@pytest.mark.parametrize(
    "token,diag", [("-1", "Negative"), ("nan", "Non-finite"), ("1D-999", "underflows")]
)
def test_bad_sigma(tmp_path, token, diag):
    p = tmp_path / "x"
    p.write_text(
        header("formal", None).replace("max_degree 2", "max_degree 0")
        + f"gfc 0 0 1 0 {token} 0"
    )
    with pytest.raises(ValueError, match=rf"Line 8, token 6, column 13: .*{diag}"):
        read_icgem(p)


def test_short_and_missing(tmp_path):
    p = tmp_path / "x"
    h = header("calibrated_and_formal", None).replace("max_degree 2", "max_degree 0")
    p.write_text(h + "gfc 0 0 0 0 1 0 2")
    with pytest.raises(ValueError, match="missing token 9"):
        read_icgem(p)
    p.write_text(h)
    with pytest.raises(ValueError, match="Incomplete"):
        read_icgem(p)
