"""Signed uncertainty controls using independent Cartesian perturbations."""

from math import atan2, cos, hypot, pi, sin

import numpy as np
import pytest
from thegeodesy import u

from pygeoid.estimation._deflection_modes import _deflection_modes

ACC = u.m / u.s**2


def wrap(angle):
    return atan2(sin(angle), cos(angle))


def angles(vector):
    # Independent finite angles of the upward plumb vector. No call to
    # the implementation or its Jacobian.
    n, e, d = vector
    return np.array([atan2(-n, d), atan2(-e, d), atan2(hypot(n, e), d), atan2(-e, -n)])


def perturbation(vector, mode, step):
    plus = angles(vector + step * mode)
    minus = angles(vector - step * mode)
    change = plus - minus
    change[-1] = wrap(change[-1])
    return change / (2 * step)


def run(ids, vectors, modes, *, missing=None, angular_unit=u.rad):
    if missing is None:
        missing = [False] * len(ids)
    return _deflection_modes(
        ids,
        vectors * ACC,
        modes={key: (ids, value * ACC) for key, value in modes.items()},
        missing=missing,
        angular_unit=angular_unit,
    )


def test_finite_tilts_signed_modes():
    ids = ("b", "a")
    g = np.array([[-3.0, 4.0, 12.0], [8.0, 8.0, 2.0]])
    modes = {
        "shared-A": np.array([[0.7, -0.3, 0.02], [-0.1, 0.6, 0.2]]),
        "shared-B": np.array([[-0.4, 0.2, -0.05], [0.3, -0.3, -0.7]]),
        "radial": g * 0.1,
    }
    result = run(ids, g, modes)
    assert result.ids == ids and result.sources == tuple(modes)
    assert result.channels == ("north", "east", "total", "azimuth")
    assert result.missing.tolist() == [False, False]
    assert not result.angle_missing.any() and not result.response_missing.any()
    assert result.angles.units == u.rad
    np.testing.assert_allclose(
        result.angles.magnitude, [angles(v) for v in g], atol=3e-15, rtol=0
    )
    # At finite tilts the central perturbation is accurate to O(step²)
    # with step 2e-5 and O(1) source modes. Allow cancellation roundoff.
    for key, mode in modes.items():
        assert result.responses[key].units == u.rad
        expected = [perturbation(v, m, 2e-5) for v, m in zip(g, mode, strict=True)]
        np.testing.assert_allclose(
            result.responses[key].magnitude, expected, atol=2e-10, rtol=0
        )
    # Common multiplicative acceleration cannot change any angle.
    np.testing.assert_allclose(
        result.responses["radial"].magnitude, 0, atol=2e-16, rtol=0
    )
    display = run(ids, g, modes, angular_unit=u.arcsecond)
    factor = 180 * 3600 / pi
    np.testing.assert_allclose(
        display.angles.magnitude, result.angles.magnitude * factor, atol=3e-10, rtol=0
    )
    for key in modes:
        np.testing.assert_allclose(
            display.responses[key].magnitude,
            result.responses[key].magnitude * factor,
            atol=3e-10,
            rtol=0,
        )


def test_small_tilt_and_linear_limit():
    g = np.array([[-2e-8, 3e-8, 10.0]])
    modes = {"small": np.array([[1e-9, 2e-9, 0.03]])}
    result = run(("p",), g, modes)
    expected = perturbation(g[0], modes["small"][0], 1e-3)
    # At this tiny tilt the projected changes are close to 1e-10 rad
    # per source. Check their linear-ratio limit without an absolute
    # tolerance large enough to admit zero.
    n, e, d = g[0]
    dn, de, dd = modes["small"][0]
    ratio = np.array([-dn / d + n * dd / d**2, -de / d + e * dd / d**2])
    np.testing.assert_allclose(
        result.responses["small"].magnitude[0, :2], ratio, rtol=3e-15, atol=0
    )
    np.testing.assert_allclose(
        result.responses["small"].magnitude[0, :3], expected[:3], rtol=1e-8, atol=1e-17
    )
    assert result.responses["small"].magnitude[0, 3] == pytest.approx(
        expected[3], rel=1e-8, abs=0
    )


def test_rotating_the_declared_meridian():
    g = np.array([[-3.0, 4.0, 5.0]])
    mode = np.array([[0.6, -0.2, 0.1]])
    angle = 0.61
    # Same body-fixed vector in a second NED meridian; rotate the modes
    # too. For a clockwise rotation of the local axes, azimuth changes
    # by minus the angle, while total tilt and its differential agree.
    rotation = np.array(
        [[cos(angle), sin(angle), 0], [-sin(angle), cos(angle), 0], [0, 0, 1]]
    )
    original = run(("pole",), g, {"mode": mode})
    g2, m2 = g @ rotation.T, mode @ rotation.T
    rotated = run(("pole",), g2, {"mode": m2})
    assert rotated.angles.magnitude[0, 2] == pytest.approx(
        original.angles.magnitude[0, 2], abs=2e-15, rel=0
    )
    assert wrap(
        rotated.angles.magnitude[0, 3] - original.angles.magnitude[0, 3] + angle
    ) == pytest.approx(0, abs=2e-15, rel=0)
    np.testing.assert_allclose(
        rotated.responses["mode"].magnitude[0, 2:],
        original.responses["mode"].magnitude[0, 2:],
        atol=2e-15,
        rtol=0,
    )
    np.testing.assert_allclose(
        rotated.responses["mode"].magnitude[0],
        perturbation(g2[0], m2[0], 2e-5),
        atol=2e-10,
        rtol=0,
    )


def test_branch_and_vertical_mask():
    ids = ("branch", "vertical", "masked", "reversed")
    g = np.array(
        [[4.0, 0.0, 3.0], [0.0, 0.0, 5.0], [np.nan, np.nan, np.nan], [0.0, 0.0, -3.0]]
    )
    mode = np.array(
        [[0.0, 1.0, 0.0], [1.0, -2.0, 0.0], [np.nan, np.nan, np.nan], [0.0, 0.0, 1.0]]
    )
    result = run(ids, g, {"cross": mode}, missing=[False, False, True, False])
    assert result.ids == ids and result.missing.tolist() == [False, False, True, False]
    assert result.angles.magnitude[0, 3] == -pi
    # The two perturbed principal angles straddle the discontinuity.
    step = 1e-5
    assert abs(angles(g[0] + step * mode[0])[3] - angles(g[0] - step * mode[0])[3]) > 6
    assert result.responses["cross"].magnitude[0, 3] == pytest.approx(
        0.25, abs=1e-15, rel=0
    )
    np.testing.assert_allclose(
        result.responses["cross"].magnitude[0],
        perturbation(g[0], mode[0], step),
        atol=2e-10,
        rtol=0,
    )
    np.testing.assert_array_equal(result.angles.magnitude[1, :3], 0)
    np.testing.assert_allclose(
        result.responses["cross"].magnitude[1, :2], [-0.2, 0.4], atol=2e-16, rtol=0
    )
    assert result.angle_missing.tolist() == [
        [False] * 4,
        [False, False, False, True],
        [True] * 4,
        [True] * 4,
    ]
    assert result.response_missing.tolist() == [
        [False] * 4,
        [False, False, True, True],
        [True] * 4,
        [True] * 4,
    ]
    assert np.isnan(result.angles.magnitude[result.angle_missing]).all()
    assert np.isnan(result.responses["cross"].magnitude[result.response_missing]).all()


def test_extreme_common_scale_and_validation():
    g = np.array([[-3.0, 4.0, 12.0]])
    mode = np.array([[0.7, -0.3, 0.02]])
    result = run(("p",), g, {"m": mode})
    huge = run(("p",), g * 1e300, {"m": mode * 1e300})
    np.testing.assert_allclose(
        huge.responses["m"].magnitude,
        result.responses["m"].magnitude,
        atol=2e-16,
        rtol=0,
    )
    disparate = run(
        ("p",), np.array([[0.0, 0.0, 1.0]]), {"m": np.array([[1e-200, 0.0, 1e200]])}
    )
    # A huge response in an inactive direction may not erase a tiny
    # but nonzero horizontal response before the signed projection.
    assert disparate.responses["m"].magnitude[0, 0] == pytest.approx(
        -1e-200, rel=1e-15, abs=0
    )
    kw = dict(modes={"m": (("p",), mode * ACC)}, missing=[False], angular_unit=u.rad)
    for bad in (
        dict(missing=[0]),
        dict(angular_unit=u.deg),
        dict(modes={"m": (("other",), mode * ACC)}),
        dict(modes={"": (("p",), mode * ACC)}),
        dict(modes={"m": (("p",), [[1, 2]] * ACC)}),
        dict(modes={"m": (("p",), [[np.nan, 0, 0]] * ACC)}),
    ):
        with pytest.raises(ValueError):
            _deflection_modes(("p",), g * ACC, **(kw | bad))
    with pytest.raises(ValueError):
        _deflection_modes(("p",), [[0, 0, np.inf]] * ACC, **kw)
