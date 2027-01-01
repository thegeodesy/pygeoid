"""Synthetic signed response and perturbed nominal substitution controls."""

from dataclasses import replace
from datetime import datetime

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.estimation._replacement_modes import _replacement_modes
from pygeoid.models import GravityModel, ModelSource
from pygeoid.models._glacial_trend import _correct_months


def fixture():
    dates = [datetime(2020, i, 1) for i in range(1, 5)]
    months = [(2020, i) for i in range(1, 4)]
    z = np.zeros(6)
    base = GravityModel(
        name="synthetic",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=1 * u.m**3 / u.s**2,
        radius=1 * u.m,
        coefficients=Harmonics([1, 0, 0, 8, 2, 0], z),
    )
    rows = []
    corrections, native, external = {}, {}, {}
    sources = ("native", "shared")
    rate = {
        "native": (z / u.day, z / u.day),
        "shared": (np.array([0, 0, 0, 0.125, 0.25, 0]) / u.day, z / u.day),
    }
    for i, key in enumerate(months):
        if i == 1:
            rows.append((key, None, dates[i], dates[i + 1], None, ()))
            native[key] = external[key] = None
            continue
        model = replace(base, source=ModelSource(f"native{i}", str(i) * 64))
        replacement = ModelSource("external", "a" * 64)
        rows.append((key, model, dates[i], dates[i + 1], datetime(2020, i + 1, 11), ()))
        corrections[key] = dict(
            release="v1",
            correction_month=key,
            correction_release="v1",
            correction_source=replacement,
            value=20 + i,
            errors={},
            normalisation="fully_normalized",
            tide_system=base.tide_system,
            gm=base.gm,
            radius=base.radius,
        )
        native[key] = (
            model.source,
            {
                "native": Harmonics([0, 0, 0, 99, 3 + i, 0], [0, 0, 1, 0, 2, 0]),
                "shared": Harmonics([0, 0, 0, 77, 1, 0], z),
            },
        )
        external[key] = replacement, "v1", {"native": 0, "shared": 5}
    trend = dict(
        replacements=corrections,
        required_months=(months[0], months[2]),
        reference=dates[0],
        window=(dates[0], dates[-1]),
        year_days=365.25,
        frame=base.frame,
        body=base.body,
        gm=base.gm,
        radius=base.radius,
        tide_system=base.tide_system,
        identity="synthetic",
    )
    options = dict(
        sources=sources,
        release="v1",
        required_months=(months[0], months[2]),
        glacial_rates=rate,
    )
    return rows, trend, native, external, options


@pytest.mark.parametrize("order", [("c20", "glacial"), ("glacial", "c20")])
def test_signed_modes_against_two_sided_nominal_perturbation(order):
    rows, trend, native, external, options = fixture()
    z = np.zeros(6) / u.day
    corrected, audit = _correct_months(rows, z, z, order=order, **trend)
    r = _replacement_modes(corrected, audit, native, external, **options)
    assert r.rows[1] == ((2020, 2), None, None)
    assert r.sources == ("native", "shared")
    assert r.provenance[1] == ((2020, 2), None, None)
    assert r.provenance[0][2] == r.provenance[2][2] == external[(2020, 1)][0]
    for i, elapsed in [(0, 10), (2, 70)]:
        modes = r.rows[i][2]
        assert modes["native"].cosine[3] == 0
        assert modes["native"].cosine[4] == 3 + i
        assert modes["native"].sine[4] == 2
        assert modes["shared"].cosine[3] == (
            5 - 0.125 * elapsed if order[0] == "c20" else 5
        )
        assert modes["shared"].cosine[4] == 1 - 0.25 * elapsed
    # Perturb the SAME labelled source at both dates and run the nominal
    # operations, keeping all unrelated source responses zero.
    eps = 2**-10
    for source in r.sources:
        outputs = []
        for sign in (-1, 1):
            perturbed, replacements = [], {}
            for key, model, *rest in rows:
                if model is not None:
                    h = native[key][1][source]
                    model = replace(
                        model,
                        coefficients=Harmonics(
                            model.coefficients.cosine + sign * eps * h.cosine,
                            model.coefficients.sine + sign * eps * h.sine,
                        ),
                    )
                    spec = trend["replacements"][key]
                    replacements[key] = spec | {
                        "value": spec["value"] + sign * eps * external[key][2][source]
                    }
                perturbed.append((key, model, *rest))
            rates = options["glacial_rates"][source]
            result, _ = _correct_months(
                perturbed,
                *(sign * eps * x for x in rates),
                order=order,
                **(trend | {"replacements": replacements}),
            )
            outputs.append(result)
        for i in (0, 2):
            h = r.rows[i][2][source]
            for channel in ("cosine", "sine"):
                diff = (
                    getattr(outputs[1][i][1].coefficients, channel)
                    - getattr(outputs[0][i][1].coefficients, channel)
                ) / (2 * eps)
                np.testing.assert_allclose(
                    diff, getattr(h, channel), rtol=0, atol=1e-11
                )
    shared = [r.rows[i][2]["shared"].cosine[3] for i in (0, 2)]
    assert shared[0] * shared[1] == (-14.0625 if order[0] == "c20" else 25)
    assert native[(2020, 1)][1]["native"].cosine[3] == 99


def test_incomplete_or_incompatible_evidence():
    rows, trend, native, external, options = fixture()
    z = np.zeros(6) / u.day
    corrected, audit = _correct_months(rows, z, z, order=("c20", "glacial"), **trend)
    jan = (2020, 1)
    for changes in [
        {"external": external | {jan: None}},
        {"external": external | {jan: (external[jan][0], "v2", external[jan][2])}},
        {
            "external": external
            | {jan: (ModelSource("other", "b" * 64), "v1", external[jan][2])}
        },
        {"external": external | {jan: (external[jan][0], "v1", {"native": 0})}},
        {"native": native | {jan: None}},
        {"required_months": ((2020, 2),)},
        {"sources": ("native", "native")},
    ]:
        args = dict(native=native, external=external, **options) | changes
        with pytest.raises(ValueError):
            _replacement_modes(corrected, audit, **args)


@pytest.mark.parametrize(
    "changed",
    [
        dict(order=("glacial", "c20")),
        dict(epoch=datetime(2020, 3, 11)),
        dict(elapsed_years=5),
        dict(history=("wrong rate",)),
    ],
)
def test_stale_audit_does_not_change_the_propagated_correction(changed):
    rows, trend, native, external, options = fixture()
    z = np.zeros(6) / u.day
    corrected, audit = _correct_months(rows, z, z, order=("c20", "glacial"), **trend)
    month, evidence = audit[0]
    stale = ((month, evidence | changed), *audit[1:])
    with pytest.raises(ValueError):
        _replacement_modes(corrected, stale, native, external, **options)
