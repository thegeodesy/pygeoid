"""Keep compensation choices, identities and coincident contributions distinct."""

from math import pi, sqrt

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.metrology import Quantity, Source
from thegeodesy.numerics import Harmonics

from pygeoid.reductions._compensation_comparison import _compensation_comparison

MASS = u.kg / u.m**2
ACC = u.m / u.s**2
GUNIT = u.m**3 / u.kg / u.s**2
G = 6.67430e-11


def layer(identity, radius, angular_c0, angular_c22, angular_s22=0):
    # Express the declared angular mass (a² sigma) on the given thin shell.
    return (
        identity,
        radius * u.m,
        Harmonics(
            [angular_c0 / radius**2, 0, 0, 0, 0, angular_c22 / radius**2],
            [0, 0, 0, 0, 0, angular_s22 / radius**2],
        ),
        MASS,
    )


def compare(choices, *, radius=8, top=None):
    if top is None:
        top = [layer("top", 4, 16, 32, -16)]
    source = Source("common observations", True)
    observed = ObservationVector(
        ("cosine", "sine", "missing"),
        Quantity.from_responses(
            [1e-5, -2e-5, 0] * ACC, {source: [[1e-6], [2e-6], [0]]}
        ),
        [False, False, True],
    )
    return _compensation_comparison(
        observed,
        [0, 0, np.nan] * u.deg,
        [0, 45, np.nan] * u.deg,
        radius=radius * u.m,
        body="Earth",
        frame="F",
        topography=top,
        choices=choices,
        balance="column",
        G=G * GUNIT,
    )


def _expected_attraction(layers, radius):
    # Independent P22 at equatorial longitude 0 and 45 degrees. Angular
    # mass coefficients are a² sigma. Inward attraction = (n+1)*4πG
    # angular_mass*(a/r)^n / ((2n+1)r²) for each selected degree.
    out = np.zeros(2)
    for _, a, h, _ in layers:
        r = a.m_as(u.m)
        c0, c22, s22 = r * r * np.array([h.cosine[0], h.cosine[5], h.sine[5]])
        out += (
            4
            * pi
            * G
            / radius**2
            * (c0 + 3 / 5 * (r / radius) ** 2 * sqrt(15) / 2 * np.array([c22, s22]))
        )
    return out


def values(rows):
    return rows.active.values.nominal.m_as(ACC)


def test_swapped_layer_ids_and_changed_common_reference_radius():
    # Cross-alternative IDs may repeat in a different order: the declared
    # support is each choice, not a pairing by layer ID across alternatives.
    # Same angular mass split, but one layer moves from radius 2 to 3.
    left = [layer("A", 2, -4, -8, 4), layer("B", 1, -12, -24, 12)]
    right = [layer("B", 3, -4, -8, 4), layer("A", 1, -12, -24, 12)]
    choices = {"left": left, "right": right}
    first = compare(choices, radius=8)
    assert tuple(x.identity for x in first.left.layers) == ("A", "B")
    assert tuple(x.identity for x in first.right.layers) == ("B", "A")
    assert tuple(x.radius.m_as(u.m) for x in first.left.layers) == (2, 1)
    assert tuple(x.radius.m_as(u.m) for x in first.right.layers) == (3, 1)
    for result, r in ((first, 8), (compare(choices, radius=16), 16)):
        assert (
            result.radius == r * u.m and result.frame == "F" and result.body == "Earth"
        )
        expected_left = _expected_attraction(left, r)
        expected_right = _expected_attraction(right, r)
        np.testing.assert_allclose(
            values(result.left.compensation_attraction),
            expected_left,
            rtol=0,
            atol=3e-25,
        )
        np.testing.assert_allclose(
            values(result.right.compensation_attraction),
            expected_right,
            rtol=0,
            atol=3e-25,
        )
        np.testing.assert_allclose(
            values(result.right_minus_left),
            expected_left - expected_right,
            rtol=0,
            atol=3e-25,
        )
        assert result.right_minus_left.mask == (False, False, True)
        assert not result.right_minus_left.values.responses
        for choice in (result.left, result.right):
            np.testing.assert_allclose(
                choice.angular_mass_residual.cosine, 0, rtol=0, atol=2e-14
            )
            np.testing.assert_allclose(
                choice.angular_mass_residual.sine, 0, rtol=0, atol=2e-14
            )
    changed = compare(choices, radius=16)
    # The unchanged degree-zero contribution cancels. Only the degree-two
    # contrast remains and its inward field scales as r^-4.
    np.testing.assert_allclose(
        values(changed.right_minus_left),
        values(first.right_minus_left) / 16,
        rtol=0,
        atol=2e-26,
    )
    assert np.all(np.abs(values(first.right_minus_left)) > 1e-14)
    reverse = compare(dict(reversed(tuple(choices.items()))), radius=8)
    np.testing.assert_array_equal(
        values(reverse.right_minus_left), -values(first.right_minus_left)
    )
    assert reverse.left.identity == "right" and reverse.right.identity == "left"


def test_coincident_opposite_layers_remain_separately_identified():
    base = layer("root", 2, -16, -32, 16)
    pos = layer("add", 1, 8, 16, -8)
    neg = layer("remove", 1, -8, -16, 8)
    out = compare({"three": [base, pos, neg], "one": [base]})
    assert tuple(x.identity for x in out.left.layers) == ("root", "add", "remove")
    assert out.left.layers[1].radius == out.left.layers[2].radius == 1 * u.m
    assert out.left.layers[1].mass.m_as(u.kg) == -out.left.layers[2].mass.m_as(u.kg)
    np.testing.assert_array_equal(
        values(out.left.layers[1].attraction), -values(out.left.layers[2].attraction)
    )
    np.testing.assert_array_equal(values(out.right_minus_left), 0)
    assert out.right_minus_left.mask == (False, False, True)
    assert not out.right_minus_left.values.responses


def test_cancelling_numeric_terms_do_not_authorise_bad_metadata():
    base = layer("root", 2, -16, -32, 16)
    pos = layer("add", 1, 8, 16, -8)
    neg = layer("remove", 1, -8, -16, 8)
    # Numerical cancellation does not legitimise repeated IDs in one
    # choice, overlap with topographic ID, an incompatible unit, or degree
    # support mismatch. Neither do zero terms bypass exterior radius rules.
    for invalid in (
        (pos[0], *neg[1:]),
        ("top", *neg[1:]),
        (*neg[:3], u.kg / u.m**3),
        (neg[0], neg[1], Harmonics([0], [0]), MASS),
        layer("remove", 9, 0, 0),
    ):
        with pytest.raises((ValueError, TypeError)):
            compare({"three": [base, pos, invalid], "one": [base]})
    # A changed common evaluation radius inside the topographic shell is
    # invalid even when both alternatives themselves are exactly equal.
    with pytest.raises(ValueError):
        compare({"a": [base, pos, neg], "b": [base, pos, neg]}, radius=3)
