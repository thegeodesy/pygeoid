from dataclasses import replace

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics, harmonic_index, harmonic_size

from pygeoid.models import GravityModel, ModelSource
from pygeoid.models._band_filter import _DegreeCut
from pygeoid.models._filter_sequence import (
    _filter_sequence,
    _GaussianStep,
    _TaperStep,
)

VERSION = "icgem-barthelmes-eq6-v1"


def field(first_degree=0):
    c = np.zeros(harmonic_size(4))
    s = c.copy()
    for n in range(first_degree, 5):
        for m in range(n + 1):
            i = harmonic_index(n, m)
            c[i] = (-1) ** m * (n + 1)
            s[i] = -m
    return GravityModel(
        name="synthetic",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        first_degree=first_degree,
        coefficients=Harmonics(c, s),
        errors={
            "formal": Harmonics(0.1 * np.abs(c), 0.1 * np.abs(s)),
            "calibrated": Harmonics(0.2 * np.abs(c), 0.3 * np.abs(s)),
        },
        source=ModelSource("original.gfc", "a" * 64),
    )


def taper(name, cutoff, width, truncate):
    return _TaperStep(name, _DegreeCut(cutoff, width, VERSION), truncate)


def smooth(name, length=180 * u.deg):
    return _GaussianStep(name, length, "halftransfer", None)


def test_composed_weights_error_channels_and_actual_bands():
    original = field()
    t, g = taper("gentle", 1, 2, True), smooth("gaussian")
    result = _filter_sequence(original, [t, g], complete=True, unfiltered=True)
    assert result.original is original
    assert result.model.source is original.source
    assert result.model.gm == original.gm and result.model.radius == original.radius
    assert (
        result.model.frame == original.frame
        and result.model.tide_system == original.tide_system
    )
    assert result.model.degree == 3 and result.model.first_degree == 0
    assert tuple(r.identity for r in result.history) == ("gentle", "gaussian")
    first, second = result.history
    assert first.input_band == (0, 4) and first.output_band == (0, 3)
    assert second.input_band == second.output_band == (0, 3)
    assert first.parameters == (VERSION, 1, 2, True)
    assert second.parameters[:4] == (180.0, str(u.deg), "halftransfer", None)
    assert first.degrees == (0, 1, 2, 3, 4)
    assert second.degrees == (0, 1, 2, 3)
    # Existing gentle transfer, factored polynomial; Gaussian half transfer
    # wavelength pi gives n=2 at exactly 1/2. Degree 3 is retained zero,
    # degree 4 genuinely unavailable in the truncated result.
    t_expected = np.array([1, 1, 0.5625, 0, 0])
    g_expected = 2.0 ** (-((np.arange(4) / 2) ** 2))
    np.testing.assert_array_equal(first.weights, t_expected)
    np.testing.assert_allclose(second.weights, g_expected, rtol=3e-15, atol=0)
    total = np.repeat(t_expected[:4] * g_expected, np.arange(1, 5))
    stop = harmonic_size(3)
    for name in ("cosine", "sine"):
        before = getattr(original.coefficients, name).copy()
        np.testing.assert_allclose(
            getattr(result.model.coefficients, name),
            before[:stop] * total,
            rtol=3e-15,
            atol=0,
        )
        for channel in ("formal", "calibrated"):
            np.testing.assert_allclose(
                getattr(result.model.errors[channel], name),
                getattr(original.errors[channel], name)[:stop] * np.abs(total),
                rtol=3e-15,
                atol=0,
            )
        np.testing.assert_array_equal(getattr(original.coefficients, name), before)
    assert result.model.coefficients.cosine[harmonic_index(2, 0)] == pytest.approx(
        3 * 0.5625 * 0.5, rel=2e-15
    )
    # Continuation uses the real returned history; result is equivalent
    # to doing both operations in a single call.
    first_only = _filter_sequence(original, [t], complete=True, unfiltered=True)
    continued = _filter_sequence(first_only, [g], complete=True)
    np.testing.assert_array_equal(
        continued.model.coefficients.cosine, result.model.coefficients.cosine
    )
    assert continued.history == result.history
    assert len(first_only.history) == 1


def test_fixed_support_commutation_but_truncation_changes_domain():
    original = field(first_degree=1)
    t = taper("small", 1, 1, False)
    g = smooth("gaussian")
    a = _filter_sequence(original, [t, g], complete=True, unfiltered=True)
    b = _filter_sequence(original, [g, t], complete=True, unfiltered=True)
    assert a.model.first_degree == b.model.first_degree == 1
    assert a.model.degree == b.model.degree == 4
    np.testing.assert_allclose(
        a.model.coefficients.cosine, b.model.coefficients.cosine, rtol=3e-15, atol=0
    )
    assert a.history[0].identity == "small" and b.history[0].identity == "gaussian"

    # Both tapers are valid on the original band. Larger then smaller
    # works; smaller then larger cannot use degrees removed by truncation.
    large = taper("large", 2, 1, True)
    small = taper("small", 1, 1, True)
    valid = _filter_sequence(original, [large, small], complete=True, unfiltered=True)
    assert valid.model.degree == 2 and valid.model.first_degree == 1
    assert [r.output_band for r in valid.history] == [(1, 3), (1, 2)]
    with pytest.raises(ValueError, match="range"):
        _filter_sequence(original, [small, large], complete=True, unfiltered=True)


def test_duplicate_detected_from_actual_history_and_alias():
    original = field()
    g = smooth("first")
    applied = _filter_sequence(original, [g], complete=True, unfiltered=True)
    with pytest.raises(ValueError, match="duplicate.*identity"):
        _filter_sequence(applied, [g], complete=True)
    with pytest.raises(ValueError, match="Duplicate filter specification"):
        _filter_sequence(applied, [smooth("alias", np.pi * u.rad)], complete=True)
    with pytest.raises(ValueError, match="Duplicate filter specification"):
        _filter_sequence(original, [g, smooth("alias")], complete=True, unfiltered=True)
    with pytest.raises(ValueError, match="reset.*history"):
        _filter_sequence(
            applied, [taper("other", 1, 0, False)], complete=True, unfiltered=True
        )
    t = taper("gentle", 1, 1, False)
    state = _filter_sequence(original, [t], complete=True, unfiltered=True)
    with pytest.raises(ValueError, match="Duplicate filter specification"):
        _filter_sequence(state, [taper("new name", 1, 1, True)], complete=True)
    with pytest.raises(ValueError, match="unfiltered"):
        _filter_sequence(original, [g], complete=True)
    # A different, explicit Gaussian width remains composable.
    other = _filter_sequence(applied, [smooth("different", 90 * u.deg)], complete=True)
    assert len(other.history) == 2
    assert other.history[0].parameters[0] == 180
    # Caller mutation of Pint instance does not rewrite recorded parameters.
    length = 180.0 * u.deg
    record = _filter_sequence(
        original, [smooth("mutable", length)], complete=True, unfiltered=True
    )
    length.ito(u.rad)
    assert record.history[0].parameters[:2] == (180.0, str(u.deg))


def test_invalid_sequence_and_empty_sequence():
    original = field()
    blank = _filter_sequence(original, [], complete=True, unfiltered=True)
    assert blank.model is original and blank.history == ()
    for steps in (
        {"step": smooth("g")},
        "g",
        [object()],
        [taper("bad", 1, 1, 1)],
        [smooth("g", -1 * u.deg)],
    ):
        with pytest.raises(ValueError):
            _filter_sequence(original, steps, complete=True, unfiltered=True)
    with pytest.raises(ValueError, match="complete"):
        _filter_sequence(original, [], complete=False, unfiltered=True)
    omitted = replace(
        original, source=ModelSource("incomplete", "b" * 64, notes=("omitted",))
    )
    with pytest.raises(ValueError, match="complete"):
        _filter_sequence(omitted, [smooth("g")], complete=True, unfiltered=True)
    zero = smooth("zero", 0 * u.deg)
    identity = _filter_sequence(original, [zero], complete=True, unfiltered=True)
    np.testing.assert_array_equal(
        identity.model.coefficients.cosine, original.coefficients.cosine
    )
    assert identity.history[0].weights == (1.0,) * 5
    forged = replace(identity, model=identity.model.select(max_degree=2))
    with pytest.raises(ValueError, match="support"):
        _filter_sequence(forged, [], complete=True)


def test_equivalent_metric_width_does_not_repeat_angular_smoothing():
    # The same angular width in metres at 6371 km can round to a
    # neighbouring binary64 sigma after converting back to radians.
    original = field()
    step = smooth("angular", 21 * u.deg)
    first = _filter_sequence(original, [step], complete=True, unfiltered=True)
    distance = np.deg2rad(21) * 6371000 * u.m
    alias = _GaussianStep("metric", distance, "halftransfer", 6371 * u.km)
    with pytest.raises(ValueError, match="Duplicate filter specification"):
        _filter_sequence(first, [alias], complete=True)
