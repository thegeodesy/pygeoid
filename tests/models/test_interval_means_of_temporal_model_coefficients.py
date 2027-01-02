from datetime import datetime, timedelta
from math import cos, nextafter, pi, sin

import numpy as np
import pytest
from scipy.integrate import quad
from thegeodesy import u

from pygeoid.models import GlobalGravityModel, ModelSource, TemporalGravityModel


def _field(entries, *, degree=0, convention="years"):
    return TemporalGravityModel(
        degree=degree,
        entries=entries,
        convention=convention,
        name="synthetic",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        source=ModelSource("synthetic", "0" * 64),
    )


def test_split_mean_and_signed_responses_against_quadrature():
    # Coefficient zero changes at t=1; C10 changes at t=2. The
    # other terms include independent origins and two equal periods
    # with different identities, and explicitly static C11/S11.
    a = (
        0,
        1,
        ("base", (1, 0)),
        (
            ("trend", ("linear", (2, 0), 2, None)),
            ("cycle", ("sine", (3, 0), 1, 4)),
            ("other", ("sine", (1, 0), 0.5, 4)),
        ),
    )
    b = (1, 4, ("base", (7, 0)), (("cos", ("cosine", (5, 0), 2, 4)),))
    c = (0, 2, ("c1", (2, 0)), (("rate", ("linear", (3, 0), 1, None)),))
    d = (2, 4, ("c2", (3, 0)), (("sine", ("sine", (-2, 0), 2, 2)),))
    m = _field(((b, a), (c, d), ((None, None, ("static", (1, -2)), ()),)), degree=1)
    result = m.mean_with_responses(0.5, 3, convention="years")
    assert isinstance(result.model, GlobalGravityModel)
    assert result.boundaries == (0.5, 1, 2, 3)
    assert result.interval == (0.5, 3)
    assert result.static_support == (2,) and result.variable_support == (0, 1)
    assert not result.model.errors and result.model.source.sha256 == m.source.sha256
    assert result.model.gm == m.gm and result.model.radius == m.radius
    assert result.model.tide_system == m.tide_system and result.model.frame == m.frame
    assert "[0.5, 3.0)" in result.model.source.notes[-2]

    # Independent quadrature of each original term over its clipped window.
    cases = (
        (
            (1, 3, "base", 7, lambda t: 1),
            (1, 3, "cos", 5, lambda t: cos(pi * (t - 2) / 2)),
            (0.5, 1, "base", 1, lambda t: 1),
            (0.5, 1, "trend", 2, lambda t: t - 2),
            (0.5, 1, "cycle", 3, lambda t: sin(pi * (t - 1) / 2)),
            (0.5, 1, "other", 1, lambda t: sin(pi * (t - 0.5) / 2)),
        ),
        (
            (0.5, 2, "c1", 2, lambda t: 1),
            (0.5, 2, "rate", 3, lambda t: t - 1),
            (2, 3, "c2", 3, lambda t: 1),
            (2, 3, "sine", -2, lambda t: sin(pi * (t - 2))),
        ),
    )
    for index, row in enumerate(cases):
        weights = [
            quad(fn, lo, hi, epsabs=1e-13, epsrel=1e-13)[0] / 2.5
            for lo, hi, _, _, fn in row
        ]
        assert [term.identity for term in result.terms[index]] == [
            term[2] for term in row
        ]
        np.testing.assert_allclose(
            [weight for _, weight in result.responses[index]],
            weights,
            atol=2e-14,
            rtol=0,
        )
        assert result.model.coefficients.cosine[index] == pytest.approx(
            sum(w * case[3] for w, case in zip(weights, row, strict=True)),
            abs=2e-13,
            rel=0,
        )
    # Original declared row order and repeated IDs survive the calculation.
    assert result.terms[0][0].window == (1, 4)
    assert result.terms[0][0].active_window == (1, 3)
    assert result.terms[0][3].identity == "trend"
    assert result.terms[0][3].weight < 0 and result.terms[0][4].weight < 0
    assert result.responses[2] == (("static", 1),)
    assert result.model.coefficients.cosine[2] == 1
    np.testing.assert_array_equal(result.model.coefficients.sine, [0, 0, -2])
    assert m.at_epoch(1, convention="years").coefficients.cosine[0] == pytest.approx(7)
    subset = m.mean_with_responses(1, 2, convention="years")
    assert subset.terms[0][2].active_window is None
    assert subset.terms[0][2].weight == 0
    with pytest.raises(ValueError, match="coverage"):
        m.mean(0.5, nextafter(4, 5), convention="years")


def test_full_period_and_vanishing_interval():
    model = _field(
        (
            (
                (
                    0,
                    2,
                    ("base", (1, 0)),
                    (
                        ("cos", ("cosine", (2, 0), 0, 1)),
                        ("sin", ("sine", (3, 0), 0, 1)),
                        ("trend", ("linear", (1, 0), 1, None)),
                    ),
                ),
            ),
        )
    )
    full = model.mean_with_responses(0, 1, convention="years")
    assert full.responses == ((("base", 1), ("cos", 0), ("sin", 0), ("trend", -0.5)),)
    assert full.model.coefficients.cosine[0] == 0.5
    start = 0.25
    short = model.mean_with_responses(start, nextafter(start, 1), convention="years")
    assert short.model.coefficients.cosine[0] == pytest.approx(
        model.at_epoch(start, convention="years").coefficients.cosine[0],
        abs=2e-15,
        rel=0,
    )
    assert dict(short.responses[0])["sin"] == pytest.approx(1, abs=2e-15)
    for start, end, conv in ((1, 1, "years"), (1, 0, "years"), (0, 1, "other")):
        with pytest.raises(ValueError):
            model.mean(start, end, convention=conv)
    gap = _field(
        (((0, 1, ("a", (1, 0)), ()), (nextafter(1, 2), 2, ("b", (2, 0)), ())),)
    )
    with pytest.raises(ValueError, match="coverage"):
        gap.mean(0, 2, convention="years")


def test_civil_leap_join_and_microseconds():
    join = datetime(2024, 2, 29)
    start = join - timedelta(days=1)
    end = join + timedelta(days=1)
    m = _field(
        (
            (
                (start, join, ("old", (1, 0)), ()),
                (
                    join,
                    end,
                    ("new", (3, 0)),
                    (("trend", ("linear", (2, 0), start, None)),),
                ),
            ),
        ),
        convention="gregorian-julian-year",
    )
    out = m.mean_with_responses(start, end, convention=m.convention)
    assert out.boundaries == (start, join, end)
    assert dict(out.responses[0])["trend"] == pytest.approx(0.75 / 365.25, abs=1e-16)
    assert out.model.coefficients.cosine[0] == pytest.approx(
        2 + 1.5 / 365.25, abs=1e-15
    )
    # Even the microsecond just before the join belongs to the old window;
    # the join itself belongs to the new one.
    tiny = m.mean_with_responses(
        join - timedelta(microseconds=1), join, convention=m.convention
    )
    assert tiny.model.coefficients.cosine[0] == 1
    assert m.mean(
        join, join + timedelta(microseconds=1), convention=m.convention
    ).coefficients.cosine[0] == pytest.approx(
        3 + 2 * (1 + 0.5e-6 / 86400) / 365.25, abs=1e-15
    )
    with pytest.raises(ValueError):
        m.mean(start, end + timedelta(microseconds=1), convention=m.convention)


def test_signed_nonzonal_mode_and_short_interval_far_from_origin():
    static = ((None, None, ("zero", (0, 0)), ()),)
    varying = ((0, 1, ("base", (1, -1)), (("cycle", ("sine", (2, -3), 0, 1)),)),)
    m = _field((static, static, varying), degree=1)
    result = m.mean_with_responses(0, 0.5, convention="years")
    weight = 2 / pi
    assert dict(result.responses[2])["cycle"] == pytest.approx(weight, abs=1e-15)
    assert result.model.coefficients.cosine[2] == pytest.approx(
        1 + 2 * weight, abs=2e-15
    )
    assert result.model.coefficients.sine[2] == pytest.approx(
        -1 - 3 * weight, abs=2e-15
    )
    # A tiny interval at year 1, with origin far away by an integer
    # number of cycles, must retain the nonzero quarter-cycle average.
    start, end = 1.0, nextafter(1.0, 2.0)
    period = 4 * (end - start)
    m = _field(
        (((start, 2, ("base", (0, 0)), (("cycle", ("sine", (1, 0), -1, period)),)),),)
    )
    assert m.mean(start, end, convention="years").coefficients.cosine[
        0
    ] == pytest.approx(2 / pi, abs=2e-15)


def test_periodic_zeros_and_small_remainders_ignore_other_validity_joins():
    cycle = (0, 1, ("base", (1, 0)), (("annual", ("cosine", (1e20, 0), 0, 1)),))
    neighbour = ((0, 0.3, ("a", (0, 0)), ()), (0.3, 1, ("b", (1, 0)), ()))
    static = ((None, None, ("zero", (0, 0)), ()),)
    model = _field(((cycle,), neighbour, static), degree=1)
    for end in (0.5, 1):
        result = model.mean_with_responses(0, end, convention="years")
        assert result.boundaries == (0, 0.3, end)
        assert dict(result.responses[0])["annual"] == 0
        assert result.model.coefficients.cosine[0] == 1

    # Removing the final epsilon years removes epsilon + O(epsilon³)
    # from the integral, even at the last representable year before 1.
    end = nextafter(1.0, 0)
    result = model.mean_with_responses(0, end, convention="years")
    assert dict(result.responses[0])["annual"] == pytest.approx(
        -(1 - end) / end, rel=1e-15, abs=0
    )


def test_unrepresentable_interval_and_response_sum():
    model = _field((((None, None, ("fixed", (1, 0)), ()),),))
    with pytest.raises(ValueError, match="Unrepresentable"):
        model.mean(-1e308, 1e308, convention="years")
    trend = ("trend", ("linear", (1e308, 0), 0, None))
    model = _field((((0, 2, ("base", (1e308, 0)), (trend,)),),))
    with pytest.raises(ValueError, match="Unrepresentable"):
        model.mean(0, 2, convention="years")
