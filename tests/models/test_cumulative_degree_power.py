"""Independent prefix and tail RMS of explicitly supported degrees."""

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models import GravityModel
from pygeoid.models._cumulative_degree_power import _cumulative_degree_power


def model(values, *, first=0):
    c = []
    for n, value in enumerate(values):
        c.extend([value] + [0] * n)
    return GravityModel(
        name="Synthetic",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=8 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics(c, [0] * len(c)),
        first_degree=first,
    )


def test_reverse_tail_avoids_huge_leading_degree_cancellation():
    m = model([1e150, 3, 4, 0])
    s = m.degree_spectrum()
    result = _cumulative_degree_power(
        s, degrees=[0, 1, 2, 3], available=[True] * 4, gap_policy="propagate"
    )
    np.testing.assert_array_equal(result.amplitude.tail.magnitude, [1e150, 5, 4, 0])
    np.testing.assert_array_equal(result.amplitude.cumulative.magnitude, [1e150] * 4)
    assert result.potential is None and result.radial is None
    np.testing.assert_array_equal(result.cumulative_count, [1, 2, 3, 4])
    np.testing.assert_array_equal(result.tail_count, [4, 3, 2, 1])
    assert not result.degree.flags.writeable
    assert not result.amplitude.tail.magnitude.flags.writeable


def test_explicit_gap_and_known_zero():
    s = model([2, 0, 9, 4]).degree_spectrum()
    kwargs = dict(degrees=[0, 1, 2, 3], available=[True, True, False, True])
    strict = _cumulative_degree_power(s, **kwargs, gap_policy="propagate")
    np.testing.assert_array_equal(
        strict.amplitude.cumulative.magnitude, [2, 2, np.nan, np.nan]
    )
    np.testing.assert_array_equal(
        strict.amplitude.tail.magnitude, [np.nan, np.nan, np.nan, 4]
    )
    skipped = _cumulative_degree_power(s, **kwargs, gap_policy="skip")
    np.testing.assert_allclose(
        skipped.amplitude.cumulative.magnitude,
        [2, 2, 2, np.sqrt(20)],
        rtol=0,
        atol=1e-15,
    )
    np.testing.assert_allclose(
        skipped.amplitude.tail.magnitude, [np.sqrt(20), 4, 4, 4], rtol=0, atol=1e-15
    )
    np.testing.assert_array_equal(skipped.available, [True, True, False, True])
    np.testing.assert_array_equal(skipped.cumulative_count, [1, 2, 2, 3])
    zero = _cumulative_degree_power(
        s, degrees=[1, 2], available=[True, False], gap_policy="skip"
    )
    np.testing.assert_array_equal(zero.amplitude.cumulative.magnitude, [0, 0])
    np.testing.assert_array_equal(zero.amplitude.tail.magnitude, [0, np.nan])


def test_physical_rms_and_declared_disjoint_selection():
    m = model([1, 3, 4])
    spectrum = m.degree_spectrum(evaluation_radius=4 * u.m)
    result = _cumulative_degree_power(
        spectrum, degrees=[0, 2], available=[True, True], gap_policy="propagate"
    )
    # GM/r=2, R/r=1/2: degree 0 potential=2, degree 2 potential=2.
    # Radial derivative adds (n+1)/r, so amplitude is 0.5 and 1.5.
    np.testing.assert_allclose(
        result.potential.cumulative.m_as(u.m**2 / u.s**2),
        [2, np.sqrt(8)],
        atol=1e-15,
        rtol=0,
    )
    np.testing.assert_allclose(
        result.radial.tail.m_as(u.m / u.s**2), [np.sqrt(2.5), 1.5], atol=1e-15, rtol=0
    )
    np.testing.assert_allclose(
        result.amplitude.tail.m_as(u.dimensionless),
        [np.sqrt(17), 4],
        atol=1e-15,
        rtol=0,
    )
    # Difference spectrum uses squared coefficient differences, not cross power.
    other = model([0, 1, 1])
    diff = m.difference_spectrum(
        other,
        min_degree=0,
        max_degree=2,
        gm=m.gm,
        radius=m.radius,
        complete=(True, True),
    )
    result = _cumulative_degree_power(
        diff, degrees=[0, 1, 2], available=[True] * 3, gap_policy="propagate"
    )
    np.testing.assert_allclose(
        result.amplitude.tail.magnitude,
        [np.sqrt(14), np.sqrt(13), 3],
        atol=1e-15,
        rtol=0,
    )


def test_unavailable_outside_retained_and_invalid_declarations():
    s = model([0, 3, 4], first=1).degree_spectrum()
    result = _cumulative_degree_power(
        s, degrees=[0, 1, 2], available=[False, True, True], gap_policy="skip"
    )
    np.testing.assert_array_equal(result.amplitude.cumulative.magnitude, [np.nan, 3, 5])
    for degrees, available, gap_policy in (
        ([0, 1, 2], [True] * 3, "skip"),
        ([1, 1], [True, True], "skip"),
        ([2, 1], [True, True], "skip"),
        ([1], [1], "skip"),
        ([1], [True], "other"),
    ):
        with pytest.raises(ValueError):
            _cumulative_degree_power(
                s, degrees=degrees, available=available, gap_policy=gap_policy
            )
    result = _cumulative_degree_power(
        s, degrees=[1, 2], available=[False, False], gap_policy="skip"
    )
    assert np.isnan(result.amplitude.cumulative.magnitude).all()
    assert np.isnan(result.amplitude.tail.magnitude).all()


def test_boolean_does_not_select_a_degree_in_a_mixed_sequence():
    spectrum = model([1, 2]).degree_spectrum()
    with pytest.raises(ValueError, match="degree"):
        _cumulative_degree_power(
            spectrum, degrees=[False, 1], available=[True, True], gap_policy="skip"
        )
