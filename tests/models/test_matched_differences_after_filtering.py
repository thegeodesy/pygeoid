from dataclasses import replace

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models import GravityModel
from pygeoid.models._degree_filter import _filtered_difference


def test_matched_difference():
    args = dict(
        name="A",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
    )
    a = GravityModel(
        **args,
        coefficients=Harmonics([1, 2, 3], [0, 0, 4]),
        errors={"formal": Harmonics([1, 1, 1], [0, 0, 1])},
    )
    b = replace(a, name="B", coefficients=Harmonics([1, 4, -1], [0, 0, 2]))
    pair = (Harmonics([1, 2, -3], [0, 0, -4]), Harmonics([1, -2, 3], [0, 0, 1]))
    kw = dict(
        filters=[([0, 1], [1, -2]), ([0, 1], [0, 0.5])],
        paired_modes={"shared": pair},
        complete=(True, True),
        mode="residual",
    )
    residual, responses = _filtered_difference(a, b, **kw)
    # Degree zero removed but remains in support; degree one sign is reversed.
    np.testing.assert_array_equal(residual.coefficients.cosine, [0, 2, -4])
    np.testing.assert_array_equal(residual.coefficients.sine, [0, 0, -2])
    np.testing.assert_array_equal(responses["shared"].cosine, [0, -4, 6])
    np.testing.assert_array_equal(responses["shared"].sine, [0, 0, 5])
    assert residual.first_degree == 0 and residual.degree == 1 and not residual.errors
    different, modes = _filtered_difference(
        a, b, **(kw | dict(mode="separate", right_filters=[([0, 1], [1, 2])]))
    )
    np.testing.assert_array_equal(different.coefficients.cosine, [-1, -10, -1])
    np.testing.assert_array_equal(different.coefficients.sine, [0, 0, -8])
    np.testing.assert_array_equal(modes["shared"].cosine, [-1, 2, -3])
    np.testing.assert_array_equal(modes["shared"].sine, [0, 0, 2])
    same, same_modes = _filtered_difference(
        a, b, **(kw | dict(mode="separate", right_filters=kw["filters"]))
    )
    np.testing.assert_array_equal(
        same.coefficients.cosine, residual.coefficients.cosine
    )
    np.testing.assert_array_equal(same_modes["shared"].sine, responses["shared"].sine)
    for change in (
        dict(right_filters=[]),
        dict(mode="separate"),
        dict(complete=(True, False)),
        dict(paired_modes={"shared": pair[0]}),
        dict(filters=[([1, 0], [1, 1])]),
    ):
        with pytest.raises(ValueError):
            _filtered_difference(a, b, **(kw | change))
    with pytest.raises(ValueError):
        _filtered_difference(a, replace(b, frame="G"), **kw)
    # Explicit high-pass support is preserved, not expanded or relabelled.
    ah, bh = [m.select(min_degree=1) for m in (a, b)]
    high, _ = _filtered_difference(
        ah, bh, **(kw | dict(filters=[([1], [-1])], paired_modes={}))
    )
    assert high.first_degree == 1 and high.degree == 1
    np.testing.assert_array_equal(high.coefficients.cosine, [0, 2, -4])


def test_order_and_response_support():
    args = dict(
        name="A",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
    )
    a = GravityModel(**args, coefficients=Harmonics([1e308], [0]))
    b = replace(a, name="B", coefficients=Harmonics([0], [0]))
    kw = dict(mode="residual", complete=(True, True), paired_modes={})
    with pytest.raises(ValueError):
        _filtered_difference(a, b, filters=[([0], [2]), ([0], [0.5])], **kw)
    out, _ = _filtered_difference(a, b, filters=[([0], [0.5]), ([0], [2])], **kw)
    assert out.coefficients.cosine[0] == 1e308
    with pytest.raises(ValueError):
        _filtered_difference(
            a,
            b,
            filters=[],
            **(
                kw
                | dict(
                    paired_modes={
                        "mode": (Harmonics([1, 0, 0], [0, 0, 0]), Harmonics([1], [0]))
                    }
                )
            ),
        )
