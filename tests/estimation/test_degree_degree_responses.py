from dataclasses import replace

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.estimation._degree_responses import _degree_responses
from pygeoid.models import GravityModel


def test_shared():
    a = GravityModel(
        name="A",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=1 * u.m**3 / u.s**2,
        radius=1 * u.m,
        coefficients=Harmonics([2, 3, 0], [0, 0, 0]),
    )
    b = replace(a, coefficients=Harmonics([1, 1, 0], [0, 0, 0]))
    x = Harmonics([1, 2, 0], [0, 0, 0])
    y = Harmonics([0, 0, 0], [0, 0, 0])
    ids, r = _degree_responses(
        a, b, [x, x], [y, x], np.eye(2), mode_ids=["A", "common"], complete=True
    )
    assert ids == ("A", "common")
    np.testing.assert_array_equal(r["power_response"], [[2, 0], [8, 0]])
    np.testing.assert_array_equal(r["power_covariance"], [[4, 16], [16, 64]])
    with pytest.raises(ValueError):
        _degree_responses(a, a, [x], [y], [[1]], mode_ids=["A"], complete=True)

    # Equal and opposite responses to a perfectly correlated source.
    # Forming the intermediate product J @ cov directly would overflow.
    _, cancel = _degree_responses(
        a,
        b,
        [x, y],
        [y, x],
        np.full((2, 2), 1e308),
        mode_ids=["left", "right"],
        complete=True,
    )
    np.testing.assert_array_equal(cancel["power_covariance"], np.zeros((2, 2)))
