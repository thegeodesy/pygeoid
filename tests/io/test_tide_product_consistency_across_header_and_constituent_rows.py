from io import BytesIO

import numpy as np
import pytest
from thegeodesy import u

from pygeoid.io._polar_records import _combined_tide_records
from pygeoid.io._record_index import _record_index
from pygeoid.io._tide_consistency import _tide_consistency

HEADER = [
    "product_type ocean_tides",
    "modelname Test",
    "earth_gravity_constant 4D14",
    "radius 6D6",
    "max_degree 6",
    "errors formal",
    "norm unnormalized",
    "water_density 1030",
]
ROWS = [
    "lovnr 2 -0.25",
    "lovnr 6 0",
    "ocs 2 1 pro +001.234 1 -2 0.01 0.02",
    "oap 2 1 pro +001.234 3 -45.000 0.04 0.05",
    "acs 3 1 retro -001.234 -4 5 0.1 0.2",
    "aap 4 2 retro -001.234 2 30 0.1 0.2",
    "ccs 6 0 pro +001.234 -0 1 0.3 0.4",
    "cap 5 2 pro 000.123 0 360.000 0 7",
]
KW = dict(
    load_families=("ocs", "oap", "ccs", "cap"),
    water_density=1.03 * u.g / u.cm**3,
    order="canonical",
)


def run(stream, header=HEADER, rows=ROWS, **kwargs):
    return _tide_consistency(
        (r.split() for r in header),
        (r.split() for r in rows),
        stream=stream,
        **(KW | kwargs),
    )


def test_mixed_product_and_readback(tmp_path):
    sink = BytesIO()
    result = run(sink)
    assert result.load_degrees == (2, 6)
    assert result.header["love"] == {2: -0.25, 6: 0}
    assert result.header["declared"] == dict(row.split() for row in HEADER)
    assert result.header["norm"] == "unnormalized"
    # Compare against independent SI conversion of 1.03 g/cm³;
    # allow one picogram/m³ for binary64 unit multiplication.
    density = result.water_density.m_as(u.kg / u.m**3)
    assert density == pytest.approx(1030.0, abs=1e-12, rel=0)
    assert result.frequencies == (
        ("pro", "+001.234"),
        ("retro", "-001.234"),
        ("pro", "000.123"),
    )
    raw = sink.getvalue()
    assert b"water_density 1030\n" in raw
    assert b"lovnr 6 0\n" in raw
    assert b"cap 5 2 pro 000.123 0 360.000 0 7\n" in raw
    assert b"ccs 6 0 pro +001.234 -0 1 0.3 0.4\n" in raw
    path = tmp_path / "tides.gfc"
    path.write_bytes(raw)
    with _record_index(
        path,
        source_limit=4096,
        content_limit=4096,
        line_limit=256,
        index_limit=4096,
    ) as index:
        actual = _combined_tide_records(index, amplitude_unit="m", phase_unit="degree")
    assert not actual.opaque
    assert actual.header["declared"] == result.header["declared"]
    assert actual.header["love"] == result.header["love"]
    assert actual.cs.keys() == result.cs.keys()
    assert actual.amplitude_phase.keys() == result.amplitude_phase.keys()
    for expected, read in (
        (result.cs, actual.cs),
        (result.amplitude_phase, actual.amplitude_phase),
    ):
        for key, record in expected.items():
            assert record["raw"] == read[key]["raw"]
            assert record["sigma"] == read[key]["sigma"]
            assert read[key]["errors"] == "formal"
    zero = actual.amplitude_phase["cap", 5, 2, "pro", "000.123"]
    assert not zero["active_phase"]
    assert zero["phase_token"] == "360.000"
    assert zero["sigma"] == (0, 7)
    # Same input declaration yields the same canonical file in any row order.
    other = BytesIO()
    run(other, HEADER[::-1], ROWS[::-1])
    assert raw == other.getvalue()


def test_optional_omissions_and_no_errors():
    header = [r.replace("errors formal", "errors no") for r in HEADER[:-2]]
    rows = ["acs 0 0 retro -001.234 0 0", "oap 4 1 pro +001.234 0 99"]
    sink = BytesIO()
    result = run(sink, header, rows, water_density=None, load_families=("oap",))
    assert result.load_degrees == ()
    assert result.water_density is None and result.header["norm"] is None
    assert "water_density" not in result.header["declared"]
    assert b"water_density" not in sink.getvalue()
    assert b"norm " not in sink.getvalue()
    assert result.amplitude_phase["oap", 4, 1, "pro", "+001.234"]["sigma"] is None


@pytest.mark.parametrize(
    "header, rows, extra, match",
    [
        (HEADER, ROWS[1:], {}, "Missing Love numbers"),
        (HEADER, ROWS + ["lovnr 02 0.5"], {}, "repeated"),
        (HEADER, ROWS + ["lovnr 7 0"], {}, "degree"),
        (HEADER, ROWS + ["ocs 7 1 pro +001.234 1 0 0 0"], {}, "degree"),
        (HEADER, ROWS + ["oap 2 3 pro +001.234 1 0 0 0"], {}, "identity"),
        (HEADER, ROWS + ["ocs 02 01 pro +001.234 0 0 0 0"], {}, "Duplicate"),
        (HEADER, ROWS + ["cap 5 2 invalid 000.123 1 0 0 0"], {}, "direction"),
        (HEADER, ROWS + ["cap 4 2 pro invalid 1 0 0 0"], {}, "identity"),
        (HEADER, ROWS + ["cap 5 1 pro 000.123 0 360 1 0"], {}, "Missing Love"),
        (HEADER, ROWS + ["ccs 5 0 pro 000.123 0 0 1 0"], {}, "Missing Love"),
        (HEADER, ROWS + ["oap 3 1 pro 000.123 1 0"], {}, "metadata"),
        (HEADER, ROWS + ["oap 3 1 pro 000.123 1 0 0 -1"], {}, "Negative"),
        (HEADER, ROWS, {"water_density": 1.03 * u.kg}, "density"),
        (HEADER, ROWS, {"water_density": 1.03 * u.kg / u.m**3}, "Density"),
        (HEADER, ROWS, {"load_families": ("ocs", "aap")}, "Missing Love"),
        (HEADER[:-1], ROWS, {"water_density": None}, "declared density"),
        (HEADER[:-2] + HEADER[-1:], ROWS, {}, "declared density and norm"),
    ],
)
def test_preflight_rejects_before_output(header, rows, extra, match):
    sink = BytesIO()
    with pytest.raises(ValueError, match=match):
        run(sink, header, rows, **extra)
    assert sink.getvalue() == b""


@pytest.mark.parametrize(
    "value", [np.complex128(1030 + 9j), np.ma.array(1030.0, mask=True)]
)
def test_invalid_density_rejected_before_writing(value):
    sink = BytesIO()
    with pytest.raises(ValueError):
        run(sink, water_density=u.Quantity(value, u.kg / u.m**3))
    assert sink.getvalue() == b""
