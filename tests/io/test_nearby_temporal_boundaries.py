"""Non-midnight minute-resolution ICGEM 2.0 joins survive canonical export."""

from datetime import datetime, timedelta
from io import BytesIO
from math import cos, pi

import numpy as np
import pytest

from pygeoid.io._record_index import _record_index
from pygeoid.io._segmented_tokens import _segmented_tokens
from pygeoid.io._temporal_input import _temporal_input
from pygeoid.io._temporal_output import _encode_temporal_gfc
from pygeoid.io._temporal_source import _temporal_source

HEADER = dict(
    modelname="Near",
    product_type="gravity_field",
    earth_gravity_constant="4",
    radius="2",
    max_degree="1",
    errors="calibrated_and_formal",
    norm="fully_normalized",
    tide_system="zero_tide",
    format="icgem2.0",
)
# HHMM, not decimal fractions of a day. Three consecutive minutes across
# a non-midnight hour rollover, with distinct error columns and periods.
A, B, C, D = ("20240229.1259", "20240229.1300", "20240229.1301", "20240229.1302")
ROWS = (
    f"acos 1 1 3 -4 13 14 15 16 {B} {C} 0.2500",
    "gfc 0 0 1 0 0 0 0 0",
    f"gfct 1 1 2 -1 1 2 3 4 {A} {B}",
    f"trnd 1 1 525960 -525960 5 6 7 8 {A} {B}",
    f"gfct 1 1 10 20 9 10 11 12 {B} {C}",
    "gfc 1 0 0 0 1 2 3 4",
    f"gfct 1 1 -7 8 17 18 19 20 {C} {D}",
)
LIMITS = dict(
    source_limit=10000, content_limit=10000, line_limit=1000, index_limit=1000
)
CONVENTION = "gregorian-julian-year"


def test_adjacent_minutes_reopen_and_select(tmp_path):
    path = tmp_path / "minutes.gfc"
    with path.open("wb") as stream:
        _encode_temporal_gfc(HEADER, [r.split() for r in ROWS], stream)
    # Exact ordered fields in the canonical output, including dates after
    # all error columns and period after both dates.
    assert path.read_text().split("end_of_head\n", 1)[1].splitlines() == list(ROWS)
    with _record_index(path, **LIMITS) as index:
        _, _, temporal, _ = _temporal_source(index)
        windows = temporal[1, 1]
        assert [span for span, _ in windows] == [(A, B), (B, C), (C, D)]
        bases = [terms["gfct", None] for _, terms in windows]
        assert [b["window"][0].civil for b in bases] == [
            datetime(2024, 2, 29, 12, 59),
            datetime(2024, 2, 29, 13, 0),
            datetime(2024, 2, 29, 13, 1),
        ]
        assert [b["errors"] for b in bases] == [
            {"calibrated": (1, 2), "formal": (3, 4)},
            {"calibrated": (9, 10), "formal": (11, 12)},
            {"calibrated": (17, 18), "formal": (19, 20)},
        ]
        term = windows[1][1]["acos", 0.25]
        assert term["raw"] == tuple(ROWS[0].split())
        assert term["raw_period"] == "0.2500"
        assert term["errors"] == {"calibrated": (13, 14), "formal": (15, 16)}
        located = [
            (term["location"], term["raw"])
            for _, terms in windows
            for term in terms.values()
        ]
        for instant, value in ((A, (2, -1)), (B, (10, 20)), (C, (-7, 8)), (D, None)):
            selected = _segmented_tokens(
                located, errors="calibrated_and_formal", max_degree=1, instant=instant
            )[1, 1]
            assert (selected["gfct", None]["values"][:2] if selected else None) == value
        model = _temporal_input(
            index, source_name=path.name, convention=CONVENTION, frame="F"
        )

    # Independent functions: 525960 minutes in a 365.25-day civil year;
    # first window trend moves one unit/minute. Cosine term uses years
    # elapsed since 13:00 and its own 0.25-year period.
    start, join, second = (
        datetime(2024, 2, 29, 12, 59),
        datetime(2024, 2, 29, 13, 0),
        datetime(2024, 2, 29, 13, 1),
    )
    for epoch in (
        start,
        join - timedelta(microseconds=1),
        join,
        join + timedelta(microseconds=1),
        second - timedelta(microseconds=1),
        second,
    ):
        if epoch < join:
            minutes = (epoch - start).total_seconds() / 60
            expected = (2 + minutes, -1 - minutes)
        elif epoch < second:
            years = (epoch - join).total_seconds() / 31557600
            factor = cos(2 * pi * years / 0.25)
            expected = (10 + 3 * factor, 20 - 4 * factor)
        else:
            expected = (-7, 8)
        model_at = model.at_epoch(epoch, convention=CONVENTION)
        np.testing.assert_allclose(
            (model_at.coefficients.cosine[2], model_at.coefficients.sine[2]),
            expected,
            atol=5e-14,
            rtol=0,
        )
    with pytest.raises(ValueError, match="window"):
        model.at_epoch(second + timedelta(minutes=1), convention=CONVENTION)


@pytest.mark.parametrize("invalid", ["20240229.1260", "20240229.125900", "20240229"])
def test_unsupported_endpoint_resolution_never_encoded(invalid):
    # Minute resolution is supported in the encoding, not second-resolution
    # decimals or an unspecified midnight. Replacing all occurrences avoids
    # confounding a precision error with orphan-term validation.
    stream = BytesIO()
    rows = [r.replace(A, invalid).split() for r in ROWS]
    with pytest.raises(ValueError):
        _encode_temporal_gfc(HEADER, rows, stream)
    assert stream.getvalue() == b""
