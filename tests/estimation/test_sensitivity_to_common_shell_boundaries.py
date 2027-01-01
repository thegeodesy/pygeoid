from decimal import Decimal, localcontext
from math import pi

import numpy as np
import pytest
from thegeodesy import gravity, u

from pygeoid.estimation._shell_modes import _shell_modes

DENSITY = u.kg / u.m**3
GUNIT = u.m**3 / u.kg / u.s**2
ACCEL = u.m / u.s**2
G = 6.67430e-11


def mode(drho, dr, dt):
    return np.asarray(drho) * DENSITY, np.asarray(dr) * u.m, np.asarray(dt) * u.m


def shell(r, rho, target, modes, **kw):
    return _shell_modes(
        np.asarray(r) * u.m,
        np.asarray(rho) * DENSITY,
        evaluation_radius=np.asarray(target) * u.m,
        **(dict(gravitational_constant=G * GUNIT, modes=modes) | kw),
    )


def physical(r, rho, target):
    # Independently evaluate the released full-cap attraction at each
    # layer's outer radius and continue the monopole to common exterior.
    total = np.zeros_like(target, dtype=float)
    for a, b, d in zip(r[:-1], r[1:], rho, strict=True):
        value = gravity.spherical_cap_attraction(
            (b - a) * u.m,
            density_contrast=d * DENSITY,
            gravitational_constant=G * GUNIT,
            reference_radius=a * u.m,
            arc_length=pi * a * u.m,
        )
        total += value.m_as(ACCEL) * (b / target) ** 2
    return total


def test_existing_layer_attraction_and_directional_perturbations():
    r = np.array([2.0, 3.0, 4.5])
    rho = np.array([2600.0, -400.0])
    target = np.array([5.0, 6.0])
    drho = np.array([8.0, -7.0])
    dr = np.array([0.03, -0.07, 0.02])
    dt = np.array([0.05, -0.04])
    out = shell(r, rho, target, {"common": mode(drho, dr, dt)})
    mass = 4 * pi / 3 * np.sum(rho * np.diff(r**3))
    dm = 4 * pi / 3 * np.sum(drho * np.diff(r**3)) + 4 * pi * (
        rho[-1] * r[-1] ** 2 * dr[-1]
        - rho[0] * r[0] ** 2 * dr[0]
        + (rho[0] - rho[1]) * r[1] ** 2 * dr[1]
    )
    expected = G * dm / target**2 - 2 * G * mass * dt / target**3
    assert tuple(out.responses) == ("common",)
    assert out.mass.m_as(u.kg) == pytest.approx(mass, rel=4e-15)
    assert out.mass_responses["common"].m_as(u.kg) == pytest.approx(dm, rel=4e-15)
    np.testing.assert_allclose(
        out.attraction.m_as(ACCEL), physical(r, rho, target), rtol=4e-15, atol=0
    )
    np.testing.assert_allclose(
        out.responses["common"].m_as(ACCEL), expected, rtol=4e-15, atol=1e-22
    )
    step = 1e-5
    numerical = (
        physical(r + step * dr, rho + step * drho, target + step * dt)
        - physical(r - step * dr, rho - step * drho, target - step * dt)
    ) / (2 * step)
    np.testing.assert_allclose(
        out.responses["common"].m_as(ACCEL), numerical, rtol=2e-8, atol=1e-15
    )


def test_equal_density_boundary_cancels_once():
    r = [2.0, 3.0, 4.0]
    modes = {"shared face": mode([0, 0], [0, 1, 0], 0)}
    same = shell(r, [2700, 2700], 5, modes)
    assert same.mass_responses["shared face"].m_as(u.kg) == 0
    assert same.responses["shared face"].m_as(ACCEL) == 0
    unequal = shell(r, [2700, 2000], 5, modes)
    expected = 4 * pi * G * (2700 - 2000) * 3**2 / 5**2
    assert unequal.responses["shared face"].m_as(ACCEL) == pytest.approx(
        expected, rel=4e-15
    )
    merged = shell([2, 4], [2700], 5, {"none": mode([0], [0, 0], 0)})
    assert same.attraction.m_as(ACCEL) == pytest.approx(
        merged.attraction.m_as(ACCEL), rel=4e-15
    )


def test_thin_layer_shared_translation_against_decimal():
    # One ulp at Earth radius: separately cubing or squaring the faces
    # destroys many significant digits of the layer volume/translation.
    a = 6378137.0
    b = np.nextafter(a, np.inf)
    target = 7000000.0
    rho = 2670.0
    out = shell(
        [a, b],
        [rho],
        target,
        {
            "common translation": mode([0], [0.25, 0.25], 0),
            "density": mode([-0.5], [0, 0], 0),
            "outer face": mode([0], [0, 1], 0),
        },
    )
    with localcontext() as ctx:
        ctx.prec = 80
        D = Decimal.from_float
        p = Decimal(
            "3.141592653589793238462643383279502884197169399375105820974944592307816406286"
        )
        aa, bb, rr = map(D, (a, float(b), target))
        g, density = D(G), D(rho)
        integral = 4 * p / 3 * (bb**3 - aa**3)
        values = {
            "nominal": g * density * integral / rr**2,
            "common translation": g
            * 4
            * p
            * density
            * (bb**2 - aa**2)
            * D(0.25)
            / rr**2,
            "density": g * integral * D(-0.5) / rr**2,
            "outer face": g * 4 * p * density * bb**2 / rr**2,
        }
    assert values["common translation"] != 0
    actual = {
        "nominal": out.attraction.m_as(ACCEL),
        **{k: v.m_as(ACCEL) for k, v in out.responses.items()},
    }
    for key, value in values.items():
        assert actual[key] == pytest.approx(float(value), rel=3e-14, abs=0)


def test_outer_surface_tangent_and_zero_centre():
    r = np.array([2.0, 3.0, 4.0])
    rho = np.array([2000.0, 1000.0])
    dr = np.array([0.0, 0.01, 0.02])
    at = shell(r, rho, 4.0, {"surface": mode([0, 0], dr, dr[-1])})
    eps = 1e-5
    numerical = (
        physical(r + eps * dr, rho, 4 + eps * dr[-1])
        - physical(r - eps * dr, rho, 4 - eps * dr[-1])
    ) / (2 * eps)
    assert at.responses["surface"].m_as(ACCEL) == pytest.approx(
        numerical, rel=2e-8, abs=1e-15
    )
    with pytest.raises(ValueError, match="tangent"):
        shell(r, rho, 4.0, {"moving face": mode([0, 0], dr, 0)})
    solid = shell([0, 4], [rho[0]], 5, {"density": mode([1], [0, 0], 0)})
    assert solid.attraction.m_as(ACCEL) == pytest.approx(
        G * 4 * pi / 3 * rho[0] * 4**3 / 25, rel=4e-15
    )
    with pytest.raises(ValueError, match="direction"):
        shell([0, 4], [rho[0]], 5, {"invalid centre": mode([0], [1, 0], 0)})


@pytest.mark.parametrize(
    "r,rho,target,modes,change",
    [
        ([2, 2], [1], 5, {"one": mode([0], [0, 0], 0)}, {}),
        ([-1, 2], [1], 5, {"one": mode([0], [0, 0], 0)}, {}),
        ([2, 4], [1], 3, {"one": mode([0], [0, 0], 0)}, {}),
        ([2, 4], [1, 2], 5, {"one": mode([0], [0, 0], 0)}, {}),
        (
            [2, 4],
            [1],
            5,
            {"one": mode([0], [0, 0], 0)},
            {"gravitational_constant": 0 * GUNIT},
        ),
        ([2, 4], [1], 5, {"one": mode([0], [0], 0)}, {}),
        ([2, 4], [1], 5, {"one": mode([np.nan], [0, 0], 0)}, {}),
        ([2, 4], [1], 5, {"one": mode([0], [0, 0], [0, 0])}, {}),
        ([2, 4], [1], 5, {" ": mode([0], [0, 0], 0)}, {}),
    ],
)
def test_invalid_inputs(r, rho, target, modes, change):
    with pytest.raises(ValueError):
        shell(r, rho, target, modes, **change)


def test_inner_face_direction_with_a_distant_fixed_boundary():
    # Increasing the cavity radius removes a sphere's surface area
    # times the local density and the displacement.
    result = shell([1, 6_400_000], [2], 7_000_000, {"inner": mode([0], [0.5, 0], 0)})
    assert result.mass_responses["inner"].m_as(u.kg) == pytest.approx(
        -4 * pi, rel=1e-15, abs=0
    )
