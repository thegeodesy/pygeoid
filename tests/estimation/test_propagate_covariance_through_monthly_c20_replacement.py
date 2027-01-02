"""Synthetic independent packed-row operator checks, no external model data."""

from dataclasses import replace
from datetime import datetime

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.estimation._replacement_covariance import _replacement_covariance
from pygeoid.models import GravityModel, ModelSource

MONTHS = [(2020, i) for i in range(1, 5)]
SUPPORT = ((3, "C"), (4, "C"), (4, "S"))
SOURCES = ("shared", "native", "slr")


def fixture():
    z = np.zeros(6)
    dates = [datetime(2020, i, 1) for i in range(1, 6)]
    model = GravityModel(
        name="Synthetic",
        body="Earth",
        frame="fixed",
        tide_system="zero-tide",
        gm=1 * u.m**3 / u.s**2,
        radius=1 * u.m,
        coefficients=Harmonics([1, 0, 0, 8, 2, 0], z),
        errors={"formal": Harmonics([0, 0, 0, 4, 5, 0], z)},
    )
    rows, native = [], {}
    for i, month in enumerate(MONTHS):
        m = None if i == 1 else replace(model, source=ModelSource(f"m{i}", str(i) * 64))
        epoch = None if m is None else datetime(2020, i + 1, 11)
        rows.append((month, m, dates[i], dates[i + 1], epoch))
        native[month] = (
            None
            if m is None
            else (
                m.source,
                {
                    "shared": Harmonics([0, 0, 0, 9, 2, 0], [0, 0, 0, 0, -1, 0]),
                    "native": Harmonics([0, 0, 0, 1, i + 1, 0], z),
                    "slr": Harmonics(z, z),
                },
            )
        )
    slr = ModelSource("SLR-synthetic", "a" * 64)
    replacements = {}
    for i in (0, 3):
        month = MONTHS[i]
        replacements[month] = dict(
            release="r1",
            correction_month=month,
            correction_release="r1",
            correction_source=slr,
            value=20 + i,
            errors={"formal": 7},
            normalisation="fully_normalized",
            tide_system=model.tide_system,
            gm=model.gm,
            radius=model.radius,
            body=model.body,
            frame=model.frame,
        )
    external = {
        month: (slr, "r1", {"shared": 2, "native": 0, "slr": i + 1})
        for i, month in enumerate(MONTHS)
        if month in replacements
    }
    return dict(
        rows=rows,
        native=native,
        replacements=replacements,
        external=external,
        source_ids=SOURCES,
        release="r1",
        required_months=(MONTHS[0],),
        support=SUPPORT,
        formal=[[4, 1, -1], [1, 3, 0.5], [-1, 0.5, 2]],
        calibrated=None,
    )


def test_dense_operator_mixed_replacement_and_unchanged_coefficients():
    # Independent explicit native+external joint operator: replaced month
    # C20 rows select external rows, and all other rows select native rows.
    native = np.array(
        [
            [9, 1, 0],
            [2, 1, 0],
            [-1, 0, 0],
            [9, 1, 0],
            [2, 3, 0],
            [-1, 0, 0],
            [9, 1, 0],
            [2, 4, 0],
            [-1, 0, 0],
        ]
    )
    j0 = np.vstack([native, [2, 0, 1], [2, 0, 4]])
    t = np.eye(11)[[9, 1, 2, 3, 4, 5, 10, 7, 8]]
    expected_j = t @ j0
    args = fixture()
    expected = t @ (j0 @ args["formal"] @ j0.T) @ t.T
    result = _replacement_covariance(**args)
    np.testing.assert_array_equal(result["response"], expected_j)
    error = np.max(np.abs(result["formal"] - expected))
    print("maximum dense operator covariance error:", error, "atol=1e-12")
    np.testing.assert_allclose(result["formal"], expected, atol=1e-12, rtol=0)
    assert result["calibrated"] is None
    assert result["rows"][0] == (MONTHS[0], 3, "C")
    assert all(row[0] != MONTHS[1] for row in result["rows"])
    assert result["formal"][0, 7] != 0  # cross-month, cross-coefficient
    assert result["models"][1][1] is None
    assert result["models"][2][1] is args["rows"][2][1]
    for i in (0, 3):
        m = result["models"][i][1]
        before = args["rows"][i][1]
        assert m.coefficients.cosine[3] == 20 + i
        assert before.coefficients.cosine[3] == 8
        np.testing.assert_array_equal(
            m.coefficients.cosine[[0, 1, 2, 4, 5]],
            before.coefficients.cosine[[0, 1, 2, 4, 5]],
        )
        np.testing.assert_array_equal(m.coefficients.sine, before.coefficients.sine)
        assert m.errors["formal"].cosine[3] == 7
        assert m.errors["formal"].cosine[4] == 5
    assert result["provenance"][0][2] == args["external"][MONTHS[0]][0]


def test_unknown_is_not_zero_and_signed_exact_cancellation():
    args = fixture()
    args["formal"] = [[np.nan, np.nan, np.nan], [np.nan, 3, 0], [np.nan, 0, 2]]
    # Difference of two identical shared-response sine coefficients.
    a, b = (MONTHS[0], 4, "S"), (MONTHS[2], 4, "S")
    c, d = (MONTHS[0], 3, "C"), (MONTHS[3], 3, "C")
    args["contrasts"] = {
        "shared_cancel": ((c, 1), (d, -1)),
        "cancel": ((a, 1), (b, -1)),
    }
    args["calibrated"] = np.zeros((3, 3))
    result = _replacement_covariance(**args)
    assert np.isnan(result["formal"][0, 0])
    np.testing.assert_array_equal(result["response"][-2], [0, 0, -3])
    assert result["formal"][-2, -2] == 18
    np.testing.assert_array_equal(result["response"][-1], 0)
    np.testing.assert_array_equal(result["formal"][-1], 0)
    np.testing.assert_array_equal(result["calibrated"], 0)


@pytest.mark.parametrize(
    "bad",
    [
        "required_gap",
        "gap_replacement",
        "missing_sources",
        "wrong_release",
        "wrong_frame",
        "wrong_epoch",
        "wrong_source",
        "duplicate_support",
        "unknown_contrast",
        "indefinite",
        "invalid_support",
        "source_mismatch",
    ],
)
def test_invalid_declarations(bad):
    a = fixture()
    first = MONTHS[0]
    if bad == "required_gap":
        a["required_months"] = (MONTHS[1],)
    elif bad == "gap_replacement":
        a["replacements"][MONTHS[1]] = a["replacements"][first]
        a["external"][MONTHS[1]] = a["external"][first]
    elif bad == "missing_sources":
        del a["external"][first][2]["native"]
    elif bad == "wrong_release":
        a["replacements"][first]["correction_release"] = "r2"
    elif bad == "wrong_frame":
        a["replacements"][first]["frame"] = "inertial"
    elif bad == "wrong_epoch":
        a["rows"][0] = (*a["rows"][0][:-1], datetime(2020, 2, 1))
    elif bad == "wrong_source":
        a["native"][first] = (ModelSource("other", "b" * 64), a["native"][first][1])
    elif bad == "duplicate_support":
        a["support"] = ((3, "S"), (3, "S"))
    elif bad == "unknown_contrast":
        a["contrasts"] = {"gap": (((MONTHS[1], 3, "C"), 1),)}
    elif bad == "indefinite":
        a["formal"] = [[1, 2, 0], [2, 1, 0], [0, 0, 1]]
    elif bad == "invalid_support":
        a["support"] = ((6, "C"),)
    elif bad == "source_mismatch":
        a["external"][first] = (
            ModelSource("other", "c" * 64),
            *a["external"][first][1:],
        )
    with pytest.raises(ValueError):
        _replacement_covariance(**a)


def test_structural_sine_zero_remains_known():
    args = fixture()
    args["support"] = ((3, "S"),)
    args["formal"] = np.full((3, 3), np.nan)
    result = _replacement_covariance(**args)
    np.testing.assert_array_equal(result["response"], 0)
    np.testing.assert_array_equal(result["formal"], 0)
