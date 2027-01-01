from decimal import Decimal, localcontext
from hashlib import sha256
from inspect import signature
from math import factorial

import pytest
from thegeodesy.numerics import Harmonics

from pygeoid.io._record_index import _record_index
from pygeoid.io._unnormalised_source import _unnormalised_source


def test_indexed_scaled(tmp_path):
    n = 40
    lines = [
        "product_type gravity_field",
        "modelname T",
        "earth_gravity_constant 4e14",
        "radius 6e6",
        "norm unnormalized",
        "max_degree 40",
        "errors calibrated_and_formal",
        "end_of_head",
    ]
    lines += [f"gfc {i} {j} 0 0 0 0 0 0" for i in range(n + 1) for j in range(i + 1)]
    lines[-1] = "gfc 40 40 1D-330 -1D-330 2D-330 0 3D-330 0"
    path = tmp_path / "x"
    path.write_text("\n".join(lines))
    kw = dict(
        source_limit=100000, content_limit=100000, line_limit=100, index_limit=100000
    )
    with _record_index(path, **kw) as idx:
        if (
            not hasattr(Harmonics, "from_packed")
            or "exponents" not in signature(Harmonics.from_packed).parameters
        ):
            with pytest.raises(NotImplementedError):
                _unnormalised_source(idx, csphase=False)
            return
        h, e, records, identity, phase = _unnormalised_source(idx, csphase=False)
        with localcontext() as ctx:
            ctx.prec = 60
            expected = float(Decimal("1e-330") * (Decimal(factorial(80)) / 162).sqrt())
        assert h.cosine[-1] == pytest.approx(expected, rel=3e-14, abs=0)
        assert h.sine[-1] == pytest.approx(-expected, rel=3e-14, abs=0)
        assert e["calibrated"].cosine[-1] == pytest.approx(
            2 * expected, rel=3e-14, abs=0
        )
        assert e["formal"].cosine[-1] == pytest.approx(3 * expected, rel=3e-14, abs=0)
        assert (
            identity[0] == sha256(path.read_bytes()).hexdigest()
            and records[-1][0] == len(lines) - 1
        )


@pytest.mark.parametrize(
    "bad",
    [
        "radius -1",
        "",
        "radius 6e6\ngravity_constant 4e14",
        "radius 6e6\ntide_system opaque",
        "radius 6e6\nmax_degree 1",
    ],
)
def test_bad_header(tmp_path, bad):
    lines = [
        "product_type gravity_field",
        "modelname M",
        "earth_gravity_constant 4e14",
        bad,
        "norm unnormalized",
        "max_degree 0",
        "errors no",
        "end_of_head",
        "gfc 0 0 1 0",
    ]
    p = tmp_path / "model"
    p.write_text("\n".join(lines))
    with _record_index(
        p, source_limit=1000, content_limit=1000, line_limit=100, index_limit=1000
    ) as idx:
        with pytest.raises(ValueError):
            _unnormalised_source(idx, csphase=False)
