"""Independent synthetic tide hand table and atomic publication checks."""

from hashlib import sha256
from zipfile import ZipFile

import pytest
from thegeodesy import u

from pygeoid.io import OceanTideModel
from pygeoid.io import _ocean_tide_model as tide

UNITS = dict(amplitude_unit="cm", phase_unit="degree", phase_cycle="360")

# This table deliberately uses unsorted header and record order, CRLF, tabs,
# exact high-precision decimal lexemes and all six constituent families.
INPUT = b"""begin_of_head
modelname TestTide
water_density 1.030D3
radius 6.37e6
errors calibrated
max_degree 3
norm unnormalized
product_type ocean_tides
earth_gravity_constant 4.01e14
end_of_head
cap 3 2 pro 001.234 2 -720.0 0.1 0.2
lovnr 3 -0.2
acs 2 0 retro -001.234 -5 6 7 8
oap 2 0 pro +001.234 0 00360.000 0 7
lovnr 2 -0.3000
ccs 3 2 pro 001.234 5 -6 0 8
aap 2 0 retro -001.234 2 -12.5 0.1 0.2
ocs 2 0 pro +001.234 -0.0 1.234567890123456789 3 4
ocs 2 0 retro +001.234 6 7 0 0
ocs 2 0 pro 001.234 8 9 0 0
"""

EXPECTED = b"""begin_of_head
product_type ocean_tides
modelname TestTide
earth_gravity_constant 4.01e14
radius 6.37e6
max_degree 3
errors calibrated
norm unnormalized
water_density 1.030D3
end_of_head
lovnr 2 -0.3000
lovnr 3 -0.2
oap 2 0 pro +001.234 0 00360.000 0 7
ocs 2 0 pro +001.234 -0.0 1.234567890123456789 3 4
ocs 2 0 retro +001.234 6 7 0 0
aap 2 0 retro -001.234 2 -12.5 0.1 0.2
acs 2 0 retro -001.234 -5 6 7 8
ocs 2 0 pro 001.234 8 9 0 0
cap 3 2 pro 001.234 2 -720.0 0.1 0.2
ccs 3 2 pro 001.234 5 -6 0 8
"""


def fixture(tmp_path, raw=INPUT):
    source = tmp_path / "source.gfc"
    source.write_bytes(raw.replace(b" ", b"\t").replace(b"\n", b"\r\n"))
    return source


def load(path, **kwargs):
    return OceanTideModel.from_file(path, **(UNITS | kwargs))


def test_hand_table_and_semantic_idempotence(tmp_path):
    source = fixture(tmp_path)
    original = source.read_bytes()
    model = load(source)
    assert model.source == (
        sha256(original).hexdigest(),
        sha256(original).hexdigest(),
        None,
    )
    header = model.header
    assert model.name == "TestTide"
    assert model.max_degree == 3
    assert header["gm"].m_as(u.m**3 / u.s**2) == 4.01e14
    assert header["radius"].m_as(u.m) == 6370000
    assert model.water_density.m_as(u.kg / u.m**3) == 1030
    assert header["norm"] == "unnormalized"
    assert header["errors"] == "calibrated"
    assert model.love_numbers == {2: -0.3, 3: -0.2}
    cs, ap = model.cs, model.amplitude_phase
    assert set(cs) == {
        ("ocs", 2, 0, "pro", "+001.234"),
        ("ocs", 2, 0, "retro", "+001.234"),
        ("ocs", 2, 0, "pro", "001.234"),
        ("acs", 2, 0, "retro", "-001.234"),
        ("ccs", 3, 2, "pro", "001.234"),
    }
    assert set(ap) == {
        ("oap", 2, 0, "pro", "+001.234"),
        ("aap", 2, 0, "retro", "-001.234"),
        ("cap", 3, 2, "pro", "001.234"),
    }
    assert cs["ocs", 2, 0, "pro", "+001.234"]["raw"][-4:] == (
        "-0.0",
        "1.234567890123456789",
        "3",
        "4",
    )
    assert cs["acs", 2, 0, "retro", "-001.234"]["values"] == (-5, 6)
    assert cs["ccs", 3, 2, "pro", "001.234"]["sigma"] == (0, 8)
    assert cs["ocs", 2, 0, "retro", "+001.234"]["values"] == (6, 7)
    zero = ap["oap", 2, 0, "pro", "+001.234"]
    assert zero["amplitude"] == 0 and not zero["active_phase"]
    assert zero["phase_token"] == "00360.000" and zero["sigma"] == (0, 7)
    assert ap["aap", 2, 0, "retro", "-001.234"]["phase"] == -12.5
    assert ap["cap", 3, 2, "pro", "001.234"]["phase"] == -720
    # Returned metadata and channel dictionaries are detached.
    header["declared"].clear()
    cs.clear()
    zero["phase_token"] = "destroyed"
    assert model.header["declared"]["modelname"] == "TestTide"
    assert model.amplitude_phase["oap", 2, 0, "pro", "+001.234"]["phase_token"] == (
        "00360.000"
    )
    path = tmp_path / "canonical.gfc"
    model.to_file(path)
    assert path.read_bytes() == EXPECTED
    assert source.read_bytes() == original
    again = load(path)
    assert model == again
    assert again.source != model.source
    second = tmp_path / "again.gfc"
    again.to_file(second)
    assert second.read_bytes() == EXPECTED


def test_no_errors_and_explicit_omissions(tmp_path):
    raw = b"""product_type ocean_tides
modelname NoErrors
max_degree 0
earth_gravity_constant 4e14
radius 6e6
errors no
end_of_head
lovnr 0 -0
ocs 0 0 retro -000.00 2 -3
oap 0 0 retro -000.00 1 360
"""
    model = load(fixture(tmp_path, raw))
    assert model.water_density is None and model.header["norm"] is None
    assert model.cs["ocs", 0, 0, "retro", "-000.00"]["sigma"] is None
    assert model.amplitude_phase["oap", 0, 0, "retro", "-000.00"]["sigma"] is None
    path = tmp_path / "output.gfc"
    model.to_file(path)
    assert b"water_density" not in path.read_bytes()
    assert b"norm " not in path.read_bytes()
    assert model == load(path)


def test_explicit_selected_input_archive(tmp_path):
    source = tmp_path / "input.zip"
    with ZipFile(source, "w") as z:
        z.writestr("model", INPUT)
        z.writestr("other", b"unrelated")
    with pytest.raises(ValueError):
        load(source)
    model = load(source, member="model")
    assert model.source == (
        sha256(source.read_bytes()).hexdigest(),
        sha256(INPUT).hexdigest(),
        "model",
    )
    destination = tmp_path / "output.gfc"
    model.to_file(destination)
    assert destination.read_bytes() == EXPECTED


@pytest.mark.parametrize(
    "raw",
    [
        INPUT.replace(b"1.030D3", b"-1"),
        INPUT.replace(b"norm unnormalized", b"norm unknown"),
        INPUT.replace(b"product_type ocean_tides", b"product_type gravity_field"),
        INPUT.replace(b"lovnr 3 -0.2", b"lovnr 4 -0.2"),
        INPUT.replace(b"lovnr 3 -0.2", b"lovnr 02 -0.2"),
        INPUT.replace(b"00360.000", b"NaN"),
        INPUT.replace(b"oap 2 0 pro +001.234 0", b"oap 2 0 pro +001.234 -1"),
        INPUT.replace(b"oap 2 0 pro", b"oap 2 0 invalid"),
        INPUT.replace(b"+001.234", b"bad"),
        INPUT.replace(b"0 7\nlovnr", b"-1 7\nlovnr"),
        INPUT.replace(b"0 7\nlovnr", b"0\nlovnr"),
        INPUT.replace(b"end_of_head", b"unknown metadata\nend_of_head"),
        INPUT.replace(b"end_of_head", b"end_of_head extra"),
        INPUT.replace(b"end_of_head", b""),
        INPUT.replace(b"begin_of_head", b"begin_of_head\nbegin_of_head"),
        INPUT + b"ocs 02 00 pro +001.234 1 2 3 4\n",
        INPUT + b"unknown record\n",
        INPUT + b"lovnr 0 0 trailing\n",
        INPUT + b"\xff\n",
    ],
)
def test_invalid_or_unrepresentable_input(tmp_path, raw):
    source = fixture(tmp_path, raw)
    with pytest.raises(ValueError):
        load(source)
    assert not list(tmp_path.glob(".model-*"))


@pytest.mark.parametrize(
    "units",
    [
        dict(amplitude_unit=""),
        dict(phase_unit="m"),
        dict(phase_cycle="1"),
        dict(phase_cycle=360),
        dict(phase_cycle="0"),
    ],
)
def test_missing_or_inconsistent_unit_evidence(tmp_path, units):
    with pytest.raises(ValueError):
        load(fixture(tmp_path), **units)


def test_constructor_detaches_mutable_inputs(tmp_path):
    source = fixture(tmp_path)
    loaded = load(source)
    rows = [list(row) for row in loaded.records]
    header = [list(row) for row in loaded.declarations]
    model = OceanTideModel(declarations=header, records=rows, **UNITS)
    rows[0][2] = "999"
    header[0][1] = "bad"
    assert model == loaded
    assert isinstance(model.records, tuple) and isinstance(model.records[0], tuple)


def test_atomic_output_default_no_clobber_and_budgets(tmp_path):
    model = load(fixture(tmp_path))
    path = tmp_path / "out.gfc"
    path.write_bytes(b"prior")
    with pytest.raises(FileExistsError):
        model.to_file(path)
    assert path.read_bytes() == b"prior"
    for changes in (
        dict(content_limit=len(EXPECTED) - 1),
        dict(source_limit=len(EXPECTED) - 1),
        dict(line_limit=30),
        dict(index_limit=8),
    ):
        with pytest.raises(ValueError):
            model.to_file(path, overwrite=True, **changes)
        assert path.read_bytes() == b"prior"
    model.to_file(
        path, overwrite=True, content_limit=len(EXPECTED), source_limit=len(EXPECTED)
    )
    assert path.read_bytes() == EXPECTED
    for bad in ("out.zip", "out.txt"):
        with pytest.raises(ValueError):
            model.to_file(tmp_path / bad)
    model.to_file(tmp_path / "out.txt", format="icgem")
    assert (tmp_path / "out.txt").read_bytes() == EXPECTED
    assert not list(tmp_path.glob(".model-*"))


@pytest.mark.parametrize(
    "replacement",
    [b"0 360 0 7", b"0 00361.000 0 7", b"0 00360.000 0 8"],
)
def test_staged_lexeme_and_error_change_never_published(
    tmp_path, monkeypatch, replacement
):
    model = load(fixture(tmp_path))
    path = tmp_path / "out.gfc"
    path.write_bytes(b"prior")
    real = tide._encode_ocean_tides

    def corrupt(header, records, stream, *, order):
        real(header, records, stream, order=order)
        stream.seek(0)
        contents = stream.read().replace(b"0 00360.000 0 7", replacement)
        stream.seek(0)
        stream.write(contents)
        stream.truncate()

    monkeypatch.setattr(tide, "_encode_ocean_tides", corrupt)
    with pytest.raises(ValueError):
        model.to_file(path, overwrite=True)
    assert path.read_bytes() == b"prior"
    assert not list(tmp_path.glob(".model-*"))


def test_stage_failure_cleanup(tmp_path, monkeypatch):
    model = load(fixture(tmp_path))
    path = tmp_path / "out.gfc"

    def fail(header, records, stream, *, order):
        stream.write(b"partial")
        raise OSError("synthetic write failure")

    monkeypatch.setattr(tide, "_encode_ocean_tides", fail)
    with pytest.raises(OSError):
        model.to_file(path)
    assert not path.exists()
    assert not list(tmp_path.glob(".model-*"))


def test_formal_layout_and_input_budget_boundaries(tmp_path):
    source = fixture(tmp_path, INPUT.replace(b"errors calibrated", b"errors formal"))
    size = source.stat().st_size
    lines = source.read_bytes().splitlines(keepends=True)
    longest = max(map(len, lines))
    for budget in (
        dict(source_limit=size - 1),
        dict(content_limit=size - 1),
        dict(line_limit=longest - 1),
        dict(index_limit=8 * len(lines)),
    ):
        with pytest.raises(ValueError):
            load(source, **budget)
    model = load(
        source,
        source_limit=size,
        content_limit=size,
        line_limit=longest,
        index_limit=8 * (len(lines) + 1),
    )
    assert model.header["errors"] == "formal"
    assert model.cs["acs", 2, 0, "retro", "-001.234"]["sigma"] == (7, 8)
    path = tmp_path / "out.gfc"
    model.to_file(path)
    assert path.read_bytes() == EXPECTED.replace(b"errors calibrated", b"errors formal")


def test_staged_noncanonical_order_never_published(tmp_path, monkeypatch):
    model = load(fixture(tmp_path))
    path = tmp_path / "out.gfc"
    real = tide._encode_ocean_tides

    def reorder(header, records, stream, *, order):
        real(header, records[::-1], stream, order="input")

    monkeypatch.setattr(tide, "_encode_ocean_tides", reorder)
    with pytest.raises(ValueError, match="order"):
        model.to_file(path)
    assert not path.exists()
    assert not list(tmp_path.glob(".model-*"))
