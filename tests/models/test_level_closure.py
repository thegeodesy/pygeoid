"""Independent monopole resubstitution and signed closure controls."""

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.gravity import harmonic_field
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing.heights import VerticalReference

from pygeoid.models._level_closure import _level_closure
from pygeoid.models._level_iteration import _level_iteration

P = u.m**2 / u.s**2
G = u.m / u.s**2
REF = VerticalReference("ellipsoidal", "sphere", "zero-tide")
OPTIONS = dict(
    datum=50 * P,
    datum_id="D",
    evaluation_datum="D",
    candidate_reference=REF,
    evaluation_reference=REF,
)


def independent(keys, h):
    # Released field evaluator independent of the algebraic solver callback.
    zero = np.zeros(len(keys)) * u.rad
    field = harmonic_field(
        Harmonics([1], [0]),
        zero,
        zero,
        10 * u.m + h,
        gm=1000 * u.m**3 / u.s**2,
        reference_radius=10 * u.m,
    )
    return keys, field.potential, field.outward, [False] * len(keys)


def test_closed_form_spherical_root_and_signed_displaced_candidates():
    def w(keys, h):
        return keys, 1000 / (10 + h.m_as(u.m)) * P, [False] * len(keys)

    def dw(keys, h):
        return keys, -1000 / (10 + h.m_as(u.m)) ** 2 * G, [False] * len(keys)

    solved = _level_iteration(
        ("root",),
        w,
        dw,
        datum=50 * P,
        lower=[0] * u.m,
        upper=[20] * u.m,
        height_tol=1e-10 * u.m,
        potential_tol=1e-10 * P,
    )
    # Closed-form radius GM/W0=20 m, h=10 m. Offsets +/-2 m
    # yield W-W0 = 50/9 and -50/11, gradients -250/81,-250/121;
    # signed local height residuals are -1.8 and +2.2, not +/-2.
    assert solved.height.m_as(u.m).tolist() == [10.0]
    ids = ("low", "root", "high")
    h = np.array([8.0, solved.height.m_as(u.m)[0], 12.0]) * u.m
    out = _level_closure(ids, h, independent, missing=[False] * 3, **OPTIONS)
    assert out.ids == ids and not out.mask.any()
    np.testing.assert_allclose(
        out.residual.m_as(P), [50 / 9, 0, -50 / 11], atol=2e-14, rtol=0
    )
    np.testing.assert_allclose(
        out.gradient.m_as(G), [-250 / 81, -2.5, -250 / 121], atol=2e-15, rtol=0
    )
    np.testing.assert_allclose(
        out.height_residual.magnitude, [-1.8, 0, 2.2], atol=1e-14, rtol=0
    )
    np.testing.assert_allclose(
        out.height_correction.magnitude, [1.8, 0, -2.2], atol=1e-14, rtol=0
    )
    assert out.reference == REF and out.datum_id == "D"


def test_missing_candidates_and_evaluator_missing():
    calls = []

    def evaluator(keys, h):
        calls.append(keys)
        return keys, [55, np.nan] * P, [-2, np.nan] * G, [False, True]

    out = _level_closure(
        ("a", "b", "c"),
        [1, np.nan, 2] * u.m,
        evaluator,
        missing=[False, True, False],
        **OPTIONS,
    )
    assert calls == [("a", "c")]
    assert out.mask.tolist() == [False, True, True]
    np.testing.assert_array_equal(out.residual.magnitude, [5, np.nan, np.nan])
    np.testing.assert_array_equal(
        out.height_correction.magnitude, [2.5, np.nan, np.nan]
    )


@pytest.mark.parametrize("gradient", [0.0, 1.0, np.nan, -np.inf, -1e-320])
def test_unusable_gradient_rejected(gradient):
    def evaluator(keys, h):
        return keys, [55] * P, [gradient] * G, [False]

    with pytest.raises(ValueError, match="Unusable|Unrepresentable"):
        _level_closure(("a",), [1] * u.m, evaluator, missing=[False], **OPTIONS)


def test_wrong_datums_and_bad_structure():
    def forbidden(*args):
        raise AssertionError("Incompatible datum must fail before evaluation")

    for changes in (
        {"evaluation_datum": "other"},
        {
            "evaluation_reference": VerticalReference(
                "ellipsoidal", "other", "zero-tide"
            )
        },
        {
            "evaluation_reference": VerticalReference(
                "orthometric", "sphere", "zero-tide"
            )
        },
    ):
        with pytest.raises(ValueError, match="datum"):
            _level_closure(
                ("a",), [1] * u.m, forbidden, missing=[False], **(OPTIONS | changes)
            )

    def bad(keys, h):
        return ("wrong",), [50] * P, [-1] * G, [False]

    with pytest.raises(ValueError, match="support"):
        _level_closure(("a",), [1] * u.m, bad, missing=[False], **OPTIONS)
