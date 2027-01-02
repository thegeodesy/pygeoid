from dataclasses import replace
from math import sqrt

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.numerics import Harmonics

from pygeoid.models import GlobalGravityModel, ModelSource
from pygeoid.models._model_pair import _ComparisonSpecification
from pygeoid.models._paired_reference_band import _paired_reference_band

GM = u.m**3 / u.s**2
E = Ellipsoid("S", "Earth", 3 * u.m, 0)
N = np.array([0, 1, 1, 2, 2, 2])


def _inputs():
    common = dict(body="Earth", frame="F", tide_system="zero-tide")
    a = GlobalGravityModel(
        **common,
        name="A",
        gm=8 * GM,
        radius=4 * u.m,
        coefficients=Harmonics([0.75, 0, -3, 4, 5, -6], [0, 0, 7, 0, -8, 9]),
        errors={"formal": Harmonics([0, 1, 2, 3, 4, 5], [0, 0, 6, 0, 7, 8])},
        source=ModelSource(
            "a.zip", "1" * 64, "nested/a.gfc", ("declared Earth frame",)
        ),
    )
    b = GlobalGravityModel(
        **common,
        name="B",
        gm=4 * GM,
        radius=2 * u.m,
        coefficients=Harmonics([1.25, 1, 3, -4, 0, 6], [0, 0, -7, 0, 8, -9]),
        errors={"calibrated": Harmonics([1, 2, 3, 4, 5, 6], [0, 0, 0, 0, 2, 3])},
        source=ModelSource(
            "b.zip", "2" * 64, "nested/b.gfc", ("declared tide convention",)
        ),
    )
    # Only structurally inactive sine slots unavailable for A; B's zeros
    # are observed and must not infer missingness from their magnitude.
    masks = (
        ([False] * 6, [True, True, False, True, False, False]),
        ([False] * 6, [False] * 6),
    )
    return a, b, masks


def _spec(lo=0, hi=2):
    return _ComparisonSpecification(
        2 * GM, 1 * u.m, "Earth", "F", "zero-tide", "4pi", lo, hi, E, (True, True)
    )


def _solve(a, b, masks, *, spec=None, degree_zero="include", **options):
    return _paired_reference_band(
        a,
        b,
        _spec() if spec is None else spec,
        **(
            dict(reference_ellipsoid=E, degree_zero=degree_zero, masked=masks) | options
        ),
    )


def test_unequal_constants_reversed_order_and_independent_physical_identity():
    a, b, masks = _inputs()
    out = _solve(a, b, masks)
    assert out.original == (a, b) and out.degree_zero == "include"
    assert out.specification.gm == 2 * GM and out.specification.radius == 1 * u.m
    # Independent dyadic reference transfer for each degree: (GM/2)*(R/1)^n.
    for original, aligned, factor in zip(
        (a, b), out.aligned, (4 * 4**N, 2 * 2**N), strict=True
    ):
        assert aligned.source is original.source and aligned.frame == "F"
        assert set(aligned.errors) == set(original.errors)
        assert aligned.first_degree == 0 and aligned.degree == 2
        np.testing.assert_array_equal(
            aligned.coefficients.cosine, original.coefficients.cosine * factor
        )
        np.testing.assert_array_equal(
            aligned.coefficients.sine, original.coefficients.sine * factor
        )
        for key, error in original.errors.items():
            np.testing.assert_array_equal(
                aligned.errors[key].cosine, error.cosine * factor
            )
            np.testing.assert_array_equal(aligned.errors[key].sine, error.sine * factor)
        # Fully normalised P00,P11,P20,P22 at equatorial lon=0, r=8 m.
        basis = np.array([1, 0, sqrt(3), -sqrt(5) / 2, 0, sqrt(15) / 2])

        def potential(model):
            return (
                model.gm.m_as(GM)
                / 8
                * np.sum(
                    basis
                    * model.coefficients.cosine
                    * (model.radius.m_as(u.m) / 8) ** N
                )
            )

        assert potential(aligned) == pytest.approx(
            potential(original), abs=2e-14, rel=0
        )
    # Physical monopoles scale to 3 and 2.5, not a substituted unit C00.
    assert [m.coefficients.cosine[0] for m in out.aligned] == [3, 2.5]
    reverse = _solve(b, a, masks[::-1])
    assert reverse.original == (b, a) and reverse.masked == out.masked[::-1]
    for x, y in zip(reverse.aligned, out.aligned[::-1], strict=True):
        assert x.source is y.source
        np.testing.assert_array_equal(x.coefficients.cosine, y.coefficients.cosine)
        np.testing.assert_array_equal(x.coefficients.sine, y.coefficients.sine)
    # Immutable mask evidence unaffected by caller changes.
    masks[0][0][0] = True
    assert not out.masked[0][0][0]


def test_degree_zero_exclusion_and_masked_term():
    a, b, masks = _inputs()
    masks[0][0][0] = True  # unavailable C00 is not treated as 0 or 1
    with pytest.raises(ValueError, match="Masked physical"):
        _solve(a, b, masks)
    # Excluding degree zero and truncating above degree one is explicit.
    masks[1][0][5] = True
    out = _solve(a, b, masks, spec=_spec(1, 1), degree_zero="exclude")
    assert (
        out.degree_zero == "exclude" and out.original[0].coefficients.cosine[0] == 0.75
    )
    assert out.masked[0][0][0] and out.masked[1][0][5]
    for model in out.aligned:
        assert model.first_degree == model.degree == 1
        assert model.coefficients.cosine[0] == 0
    # An observed zero C10 is still available. Mask the actual term and
    # it must refuse rather than infer that a numerical zero is harmless.
    masks[0][0][1] = True
    with pytest.raises(ValueError, match="Masked physical"):
        _solve(a, b, masks, spec=_spec(1, 1), degree_zero="exclude")
    masks[0][0][1] = False
    masks[1][1][2] = True
    with pytest.raises(ValueError, match="Masked physical"):
        _solve(a, b, masks, spec=_spec(1, 1), degree_zero="exclude")


def test_invalid_reference_and_mask_declarations():
    a, b, masks = _inputs()
    for options in (
        dict(degree_zero="guess"),
        dict(degree_zero="exclude"),
        dict(spec=_spec(1, 1)),
        dict(spec=_spec(0, 3)),
        dict(reference_ellipsoid=Ellipsoid("T", "Earth", 4 * u.m, 0)),
        dict(spec=replace(_spec(), complete=(True, False))),
        dict(spec=replace(_spec(), normalisation="unnormalised")),
    ):
        with pytest.raises((ValueError, TypeError)):
            _solve(a, b, masks, **options)
    for model in (
        replace(b, frame="G"),
        replace(b, tide_system="tide-free"),
        replace(b, source=ModelSource("bad", "a" * 64, notes=("omitted support",))),
    ):
        with pytest.raises(ValueError):
            _solve(a, model, masks)
    for wrong in (
        [],
        (masks[0],),
        (([0] * 6, [False] * 6), masks[1]),
        (([False] * 3, [False] * 6), masks[1]),
        ((np.ma.array([False] * 6, mask=False), [False] * 6), masks[1]),
    ):
        with pytest.raises(ValueError):
            _solve(a, b, wrong)
