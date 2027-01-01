import math

import numpy as np
import pytest
from thegeodesy import u

from pygeoid.reductions._point_anomaly import _compare_point_anomalies


def test_monopole():
    # Independent spherical W=GM/r and U=GM0/r. Q has equal normal potential.
    ids = ("monopole", "oblique", "zero")
    unit = u.m / u.s**2
    gm, gm0, radius = 120.0, 100.0, 5.0
    q_radius = gm0 * radius / gm
    actual = (ids, [[0, 0, gm / radius**2], [3, 0, 4], [0, 0, 4]] * unit)
    p = (ids, [[0, 0, gm0 / radius**2], [0, 0, 4], [0, 0, 4]] * unit)
    q = (ids, [[0, 0, gm0 / q_radius**2], [0, 0, 6], [0, 0, 4]] * unit)
    # Difference in point potentials; independent derivatives from 1/r.
    t = (gm - gm0) / radius
    radial = -(gm - gm0) / radius**2
    kw = dict(
        ids=ids,
        potential=(ids, [t, 0, 0] * u.m**2 / u.s**2),
        radial_derivative=(ids, [radial, 0, 0] * unit),
        radius=(ids, [radius] * 3 * u.m),
    )
    result = _compare_point_anomalies(actual, p, q, **kw)
    # Exact magnitude comparison does not substitute radial projection.
    assert result.ids == result.q_ids == ids
    np.testing.assert_allclose(
        result.disturbance.m_as(unit),
        [gm / radius**2 - gm0 / radius**2, math.hypot(3, 4) - 4, 0],
        rtol=0,
        atol=3e-15,
    )
    np.testing.assert_allclose(
        result.anomaly.m_as(unit),
        [gm / radius**2 - gm0 / q_radius**2, math.hypot(3, 4) - 6, 0],
        rtol=0,
        atol=3e-15,
    )
    np.testing.assert_allclose(
        result.spherical_disturbance.m_as(unit), [0.8, 0, 0], rtol=0, atol=3e-15
    )
    np.testing.assert_allclose(
        result.spherical_anomaly.m_as(unit), [-0.8, 0, 0], rtol=0, atol=3e-15
    )

    missing = _compare_point_anomalies(actual, p, None, **kw)
    assert missing.q_ids == () and missing.anomaly is None
    np.testing.assert_array_equal(
        missing.disturbance.m_as(unit), result.disturbance.m_as(unit)
    )
    partial = _compare_point_anomalies(
        actual, p, (("zero", "monopole"), q[1][[2, 0]]), **kw
    )
    assert partial.q_ids == ("zero", "monopole")
    np.testing.assert_array_equal(
        partial.anomaly.m_as(unit), result.anomaly.m_as(unit)[[2, 0]]
    )
    with pytest.raises(ValueError):
        _compare_point_anomalies(actual, p, (("unknown",), q[1][:1]), **kw)
    for change in (
        dict(radius=(ids, [5, 0, 5] * u.m)),
        dict(radial_derivative=(ids[::-1], [0, 0, 0] * unit)),
    ):
        with pytest.raises(ValueError):
            _compare_point_anomalies(actual, p, q, **(kw | change))
