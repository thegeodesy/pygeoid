"""Fixed degree multipliers versus explicitly radius-dependent smoothing."""

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models import GlobalGravityModel, ModelSource
from pygeoid.models._degree_filter import _degree_filter
from pygeoid.models._degree_taper import _degree_taper
from pygeoid.models._gaussian_smoothing import GaussianFilter

NEW_GM = 2e14 * u.m**3 / u.s**2
NEW_RADIUS = 3000 * u.km


def _model():
    return GlobalGravityModel(
        name="Synthetic",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4e14 * u.m**3 / u.s**2,
        radius=6000 * u.km,
        coefficients=Harmonics(
            [1, 2, -3, 4, 5, -6, 7, -8, 9, -10],
            [0, 0, 4, 0, -5, 6, 0, 7, -8, 9],
        ),
        errors={
            "formal": Harmonics([1] * 10, [0, 0, 2, 0, 2, 2, 0, 2, 2, 2]),
            "calibrated": Harmonics([3] * 10, [0, 0, 4, 0, 4, 4, 0, 4, 4, 4]),
        },
        source=ModelSource("synthetic", "0" * 64),
    )


def test_fixed_taper_commutes_with_reference_change():
    model = _model()
    degrees, weights = _degree_taper(0, 3, cutoff=1, transition_width=2)
    # Independent gentle taper: (1-x²)², x clipped to [0,1].
    # Degree 1 is the cutoff, degree 2 halfway, degree 3 is fully removed.
    np.testing.assert_array_equal(degrees, [0, 1, 2, 3])
    np.testing.assert_array_equal(weights, [1, 1, 9 / 16, 0])
    before = _degree_filter(model, degrees, weights, complete=True).with_reference(
        gm=NEW_GM, radius=NEW_RADIUS
    )
    after = _degree_filter(
        model.with_reference(gm=NEW_GM, radius=NEW_RADIUS),
        degrees,
        weights,
        complete=True,
    )

    # Conservation of GM*R^n*C_nm and same factor for S_nm gives
    # rescaling 2*2^n. Every factor here is dyadic, so exact equality
    # is appropriate, including the taper transition's zero endpoint.
    expected = np.repeat([2, 4, 8 * 9 / 16, 0], [1, 2, 3, 4])
    for original, first, second in (
        (model.coefficients, before.coefficients, after.coefficients),
        *((model.errors[k], before.errors[k], after.errors[k]) for k in model.errors),
    ):
        for channel in ("cosine", "sine"):
            values = getattr(original, channel) * expected
            np.testing.assert_array_equal(getattr(first, channel), values)
            np.testing.assert_array_equal(getattr(second, channel), values)
    assert before.degree == after.degree == 3
    assert before.source is model.source and after.source is model.source
    assert before.frame == after.frame == model.frame
    assert before.tide_system == after.tide_system == model.tide_system
    assert model.coefficients.cosine[-1] == -10
    with pytest.raises(ValueError):
        _degree_taper(0, 3, cutoff=1, transition_width=3)


def test_metric_width_recomputed_for_different_conversion_radius():
    old = _model()
    new = old.with_reference(gm=NEW_GM, radius=NEW_RADIUS)
    # Conversion radius is an explicit physical smoothing choice, not
    # automatically the expansion radius. A fixed choice commutes;
    # deliberately reattaching it to the changed radius changes sigma.
    length = 6000 * u.km
    previous = GaussianFilter(
        length=length, radius=old.radius, definition="6sigma", identity="old radius"
    )
    changed = GaussianFilter(
        length=length, radius=new.radius, definition="6sigma", identity="new radius"
    )
    kwargs = dict(complete=True, modes={}, previous=())
    first = previous.apply(old, **kwargs).filtered.with_reference(
        gm=NEW_GM, radius=NEW_RADIUS
    )
    fixed = previous.apply(new, **kwargs).filtered
    recomputed = changed.apply(new, **kwargs).filtered

    # Independent Gaussian T_n=exp(-(n L/(6 R))²/2).
    n = np.repeat(np.arange(4), [1, 2, 3, 4])
    old_transfer = np.exp(-0.5 * (n / 6) ** 2)
    new_transfer = np.exp(-0.5 * (n / 3) ** 2)
    scale = 2.0 * 2.0**n
    for original, p, q, r in (
        (
            old.coefficients,
            first.coefficients,
            fixed.coefficients,
            recomputed.coefficients,
        ),
        *(
            (old.errors[k], first.errors[k], fixed.errors[k], recomputed.errors[k])
            for k in old.errors
        ),
    ):
        for channel in ("cosine", "sine"):
            source = getattr(original, channel) * scale
            # A few floating-point operations including exp; relative
            # tolerance accommodates ordinary binary64 rounding.
            np.testing.assert_allclose(
                getattr(p, channel), source * old_transfer, rtol=3e-15, atol=0
            )
            np.testing.assert_allclose(
                getattr(q, channel), source * old_transfer, rtol=3e-15, atol=0
            )
            np.testing.assert_allclose(
                getattr(r, channel), source * new_transfer, rtol=3e-15, atol=0
            )
    assert first.coefficients.cosine[0] == recomputed.coefficients.cosine[0]
    # Both nonzero degree-2 zonal and tesseral components are attenuated
    # more strongly by the smaller conversion radius.
    assert abs(recomputed.coefficients.cosine[3]) < abs(fixed.coefficients.cosine[3])
    assert abs(recomputed.coefficients.sine[4]) < abs(fixed.coefficients.sine[4])
