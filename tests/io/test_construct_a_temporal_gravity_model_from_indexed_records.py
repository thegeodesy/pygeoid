from datetime import datetime, timedelta
from hashlib import sha256
from math import cos, pi, sin
from zipfile import ZipFile

import numpy as np
import pytest
from thegeodesy import u

from pygeoid.io._record_index import _record_index
from pygeoid.io._temporal_input import _temporal_input
from pygeoid.models._temporal_model import TemporalGravityModel

HEADER = """format icgem2.0
modelname Synthetic
product_type gravity_field
earth_gravity_constant 4e14
radius 6e6
max_degree 1
errors calibrated_and_formal
norm fully_normalized
tide_system zero_tide
end_of_head
"""
ROWS = """gfc 0 0 1 0 0 7 8 0
gfc 1 0 0 0 0 0 0 0
gfct 1 1 3 4 1 2 3 4 20200301.0000 20200305.0000
trnd 1 1 365.25 -365.25 5 6 7 8 20200301.0000 20200305.0000
acos 1 1 1 -2 9 10 11 12 20200301.0000 20200305.0000 1.0D+0
asin 1 1 -2 1 0 0 0 0 20200301.0000 20200305.0000 0.5
gfct 1 1 10 20 1 2 3 4 20200229.0000 20200301.0000
trnd 1 1 730.50 365.25 5 6 7 8 20200229.0000 20200301.0000
gfct 1 1 6 7 0 0 0 0 20200306.0000 20200307.0000
"""
LIMITS = dict(source_limit=4000, content_limit=4000, line_limit=200, index_limit=1000)
CONVENTION = "gregorian-julian-year"


def load(path, *, member=None, convention=CONVENTION):
    with _record_index(path, member=member, **LIMITS) as index:
        return _temporal_input(
            index, source_name=path.name, frame="F", convention=convention
        )


def test_model_at_interval_boundary_and_new_origin(tmp_path):
    path = tmp_path / "source.zip"
    raw = (HEADER + ROWS).encode()
    with ZipFile(path, "w") as archive:
        archive.writestr("model.gfc", raw)
        archive.writestr("other.txt", b"unselected")
    model = load(path, member="model.gfc")
    assert isinstance(model, TemporalGravityModel)
    assert model.degree == 1
    assert model.body == "Earth"
    assert model.frame == "F"
    assert model.name == "Synthetic"
    assert model.gm == 4e14 * u.m**3 / u.s**2
    assert model.radius == 6e6 * u.m
    assert model.tide_system == "zero-tide"
    assert model.source.file == path.name
    assert model.source.member == "model.gfc"
    assert model.source.sha256 == sha256(path.read_bytes()).hexdigest()
    assert f"Selected content SHA-256 {sha256(raw).hexdigest()}" in model.source.notes
    assert "Errors calibrated_and_formal" in model.source.notes
    # Required lexemes include inactive zonal sine errors and both sigma
    # pairs, with no decimal reformatting or conflation of record labels.
    for i, row in enumerate(ROWS.splitlines(), 11):
        assert f"line {i}: {row}" in model.source.notes

    boundary = datetime(2020, 3, 1)
    before = boundary - timedelta(hours=12)
    assert model.at_epoch(
        before, convention=CONVENTION
    ).coefficients.cosine.tolist() == [
        1,
        0,
        11,
    ]
    result = model.at_epoch_with_responses(boundary, convention=CONVENTION)
    assert result.model.coefficients.cosine.tolist() == [1, 0, 4]
    assert result.model.coefficients.sine.tolist() == [0, 0, 2]
    assert result.static_support == (0, 1)
    assert result.variable_support == (2,)
    assert dict(result.responses[2]) == {
        "line 13": 1,
        "line 14": 0,
        "line 15": 1,
        "line 16": 0,
    }
    # Independent scalar formula at one day after the new window start.
    # 2e-14 absolute is ~20 binary64 epsilons at these coefficient scales;
    # no relative tolerance or physical-field uncertainty is assumed.
    later = model.at_epoch(boundary + timedelta(days=1), convention=CONVENTION)
    phase = 2 * pi / 365.25
    expected = [
        4 + cos(phase) - 2 * sin(2 * phase),
        3 - 2 * cos(phase) + sin(2 * phase),
    ]
    actual = [later.coefficients.cosine[2], later.coefficients.sine[2]]
    np.testing.assert_allclose(actual, expected, atol=2e-14, rtol=0)
    assert not later.errors  # No propagation/independence is inferred.
    assert model.entries[2][1][3][1][1][-1] == 1
    assert model.entries[2][1][3][2][1][-1] == 0.5
    for epoch in (datetime(2020, 2, 28), datetime(2020, 3, 5), datetime(2020, 3, 7)):
        with pytest.raises(ValueError, match="window"):
            model.at_epoch(epoch, convention=CONVENTION)
    assert (
        model.at_epoch(datetime(2020, 3, 6), convention=CONVENTION).coefficients.cosine[
            2
        ]
        == 6
    )


def test_static_only(tmp_path):
    path = tmp_path / "static.gfc"
    path.write_text(
        HEADER
        + ROWS.splitlines()[0]
        + "\n"
        + ROWS.splitlines()[1]
        + "\ngfc 1 1 0 2 0 0 0 0\n"
    )
    model = load(path)
    assert all(windows[0][:2] == (None, None) for windows in model.entries)
    for epoch in (datetime(1900, 1, 1), datetime(2200, 1, 1)):
        result = model.at_epoch_with_responses(epoch, convention=CONVENTION)
        assert result.model.coefficients.cosine.tolist() == [1, 0, 0]
        assert result.model.coefficients.sine.tolist() == [0, 0, 2]
        assert result.static_support == (0, 1, 2)
        assert not result.variable_support


@pytest.mark.parametrize(
    "before,after",
    [
        ("format icgem2.0\n", ""),
        ("format icgem2.0", "format icgem1.0"),
        ("norm fully_normalized", "norm unnormalized"),
        ("radius 6e6\n", ""),
        ("gfc 1 0 0 0 0 0 0 0\n", ""),
        ("20200229.0000 20200301.0000", "20200229.0000 20200302.0000"),
        ("5 6 7 8 20200301", "5 6 -7 8 20200301"),
    ],
)
def test_invalid_inputs(tmp_path, before, after):
    path = tmp_path / "invalid.gfc"
    path.write_text((HEADER + ROWS).replace(before, after))
    with pytest.raises(ValueError):
        load(path)


def test_convention_and_closed_index(tmp_path):
    path = tmp_path / "source.gfc"
    path.write_text(HEADER + ROWS)
    with pytest.raises(ValueError, match="convention"):
        load(path, convention="decimal-years")
    with _record_index(path, **LIMITS) as index:
        pass
    with pytest.raises(ValueError, match="closed"):
        _temporal_input(index, source_name=path.name, convention=CONVENTION)
