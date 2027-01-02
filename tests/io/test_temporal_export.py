"""Public bounded-model export and explicit legacy parameter stream tests."""

from dataclasses import replace
from datetime import datetime, timedelta
from math import cos, pi, sin

import numpy as np
import pytest

from pygeoid.io._record_index import _record_index
from pygeoid.io._temporal_export import _write_temporal_records
from pygeoid.io._temporal_input import _temporal_input
from pygeoid.io._temporal_source import _temporal_source

CONVENTION = "gregorian-julian-year"
LIMITS = dict(source_limit=10000, content_limit=10000, line_limit=256, index_limit=4096)
LAYOUTS = ("no", "formal", "calibrated", "calibrated_and_formal")
WIDTH = dict(no=5, formal=7, calibrated=7, calibrated_and_formal=9)


def header(errors, version):
    return dict(
        modelname="Synthetic",
        product_type="gravity_field",
        earth_gravity_constant="4D0",
        radius="2D0",
        max_degree="1",
        errors=errors,
        norm="fully_normalized",
        tide_system="zero_tide",
        format=version,
    )


def row(kind, n, m, c, s, layout, i, *tail):
    # Different error values for every parameter and channel detect swaps.
    sigma = [str(i * 10 + j + 1) for j in range(WIDTH[layout] - 5)]
    return (kind, str(n), str(m), str(c), str(s), *sigma, *tail)


def fixture(errors):
    first = ("20200229.0000", "20200301.0000")
    later = ("20200301.0000", "20200305.0000")
    longer = ("20200228.0000", "20200306.0000")
    entries = [
        ("gfc", 0, 0, 1, 0, ()),
        ("trnd", 1, 1, "730.50", "365.25", first),
        ("gfct", 1, 0, 2, 0, longer),
        ("trnd", 1, 0, "365.25", 0, longer),
        ("gfct", 1, 1, 10, 20, first),
        ("asin", 1, 1, -2, 1, (*later, "0.5D0")),
        ("gfct", 1, 1, 3, 4, later),
        ("acos", 1, 1, 1, -2, (*later, "1.0D0")),
        ("trnd", 1, 1, "365.25", "-365.25", later),
    ]
    return tuple(
        row(k, n, m, c, s, errors, i, *tail)
        for i, (k, n, m, c, s, tail) in enumerate(entries)
    )


def load(path):
    with _record_index(path, **LIMITS) as idx:
        return _temporal_input(idx, source_name=path.name, convention=CONVENTION)


def source_file(path, head, records):
    path.write_text(
        "".join(f"{k}\t{v}\n" for k, v in reversed(tuple(head.items())))
        + "end_of_head\n"
        + "\n".join("\t".join(r) for r in records)
        + "\n"
    )


@pytest.mark.parametrize("errors", LAYOUTS)
def test_bounded_public_export(tmp_path, errors):
    rows = fixture(errors)
    source = tmp_path / "source.gfc"
    source_file(source, header(errors, "icgem2.0"), rows)
    m = load(source)
    epochs = [datetime(2020, 2, 29, 12), datetime(2020, 3, 1), datetime(2020, 3, 2)]
    path = tmp_path / "output.gfc"
    m.to_file(path, epochs=epochs)
    # Canonical one-space lexeme order with date/period AFTER sigma pairs.
    assert path.read_text().split("end_of_head\n")[1].splitlines() == [
        " ".join(r) for r in rows
    ]
    reopened = load(path)
    phase = 2 * pi / 365.25
    expected = [
        ([1, 3.5, 11], [0, 0, 20.5]),
        ([1, 4, 4], [0, 0, 2]),
        (
            [1, 5, 4 + cos(phase) - 2 * sin(2 * phase)],
            [0, 0, 3 - 2 * cos(phase) + sin(2 * phase)],
        ),
    ]
    for epoch, (c, s) in zip(epochs, expected, strict=True):
        out = reopened.at_epoch(epoch, convention=CONVENTION)
        # Independent arithmetic for leap day, the boundary and the new origin.
        np.testing.assert_allclose(out.coefficients.cosine, c, atol=2e-14, rtol=0)
        np.testing.assert_allclose(out.coefficients.sine, s, atol=2e-14, rtol=0)
    with pytest.raises(ValueError, match="window"):
        reopened.at_epoch(datetime(2020, 3, 5), convention=CONVENTION)
    assert source.read_text().startswith("format\ticgem2.0")
    assert reopened.source.sha256 != m.source.sha256
    with pytest.raises(FileExistsError):
        m.to_file(path, epochs=epochs)
    m.to_file(path, epochs=epochs, overwrite=True)


@pytest.mark.parametrize("errors", LAYOUTS)
@pytest.mark.parametrize("family", ["dot", "periodic"])
def test_explicit_legacy_stream(tmp_path, errors, family):
    k = "dot" if family == "dot" else "trnd"
    rows = [
        row(k, 1, 1, 2, -3, errors, 0),
        row("gfc", 0, 0, 1, 0, errors, 1),
        row("gfct", 1, 1, 10, 20, errors, 2, "20200229"),
    ]
    if family == "periodic":
        rows += [
            row("asin", 1, 1, 4, -5, errors, 3, "0.5D0"),
            row("acos", 1, 1, -6, 7, errors, 4, "1D0"),
        ]
    path = tmp_path / "legacy.gfc"
    epoch = datetime(2020, 2, 29) + timedelta(days=30)
    _write_temporal_records(
        path,
        header=header(errors, "icgem1.0"),
        records=rows,
        epochs=[epoch],
        convention=CONVENTION,
        legacy_origin="midnight",
    )
    assert path.read_text().split("end_of_head\n")[1].splitlines() == [
        " ".join(r) for r in rows
    ]
    with _record_index(path, **LIMITS) as index:
        h, _, terms, _ = _temporal_source(index)
        group = terms[1, 1]
        assert h[b"errors"] == errors
        assert group["trnd", None]["kind"] == k
        assert group["gfct", None]["date"].raw == "20200229"
        assert group["gfct", None]["raw"] == rows[2]
        # Evaluate the reopened lexemes independently of the writer kernel.
        t = 30 / 365.25
        c = group["gfct", None]["C"] + t * group["trnd", None]["C"]
        s = group["gfct", None]["S"] + t * group["trnd", None]["S"]
        if family == "periodic":
            c += group["asin", 0.5]["C"] * sin(4 * pi * t) + group["acos", 1.0][
                "C"
            ] * cos(2 * pi * t)
            s += group["asin", 0.5]["S"] * sin(4 * pi * t) + group["acos", 1.0][
                "S"
            ] * cos(2 * pi * t)
            assert c == pytest.approx(
                10 + 2 * t + 4 * sin(4 * pi * t) - 6 * cos(2 * pi * t), abs=2e-14, rel=0
            )
            assert s == pytest.approx(
                20 - 3 * t - 5 * sin(4 * pi * t) + 7 * cos(2 * pi * t), abs=2e-14, rel=0
            )
        else:
            assert c == 10 + 2 * t and s == 20 - 3 * t


def test_refuse_loss_or_stale_evidence(tmp_path):
    rows = fixture("formal")
    src = tmp_path / "input.gfc"
    source_file(src, header("formal", "icgem2.0"), rows)
    m = load(src)
    path = tmp_path / "out.gfc"
    path.write_text("preserve")
    options = dict(epochs=[datetime(2020, 3, 1)], overwrite=True)
    for invalid in (
        {"version": "icgem1.0"},
        {"errors": "no"},
        {"records": rows[:-1]},
        {"epochs": []},
        {"epochs": [datetime(2020, 3, 6)]},
        {"member": "m.gfc"},
    ):
        with pytest.raises(ValueError):
            m.to_file(path, **(options | invalid))
        assert path.read_text() == "preserve"
    with pytest.raises(ValueError):
        replace(m, frame="F").to_file(path, **options)
    changed = list(m.entries)
    lo, hi, (label, pair), terms = changed[2][0]
    changed[2] = ((lo, hi, (label, (pair[0] + 1, pair[1])), terms), *changed[2][1:])
    # Changed window is deliberately outside the probe epoch.
    with pytest.raises(ValueError, match="parameters"):
        replace(m, entries=changed).to_file(path, **options)
    with pytest.raises(ValueError, match="records"):
        replace(m, source=replace(m.source, notes=())).to_file(
            path, errors="formal", **options
        )
    explicit = replace(m, source=replace(m.source, notes=()))
    explicit.to_file(path, records=rows, errors="formal", **options)
    assert not list(tmp_path.glob(".model-*"))


def test_explicit_format_allows_a_plain_extensionless_destination(tmp_path):
    source = tmp_path / "source.gfc"
    source_file(source, header("no", "icgem2.0"), fixture("no"))
    model = load(source)
    epochs = [datetime(2020, 3, 1)]
    target = tmp_path / "solution"
    with pytest.raises(ValueError):
        model.to_file(target, epochs=epochs)
    model.to_file(target, epochs=epochs, format="icgem")
    assert load(target).degree == 1
    with pytest.raises(ValueError):
        model.to_file(tmp_path / "a.zip", epochs=epochs, format="icgem")
