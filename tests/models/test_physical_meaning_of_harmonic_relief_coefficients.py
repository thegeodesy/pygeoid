"""Independent fully normalised angular height controls."""

from dataclasses import replace

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch
from thegeodesy.referencing.heights import VerticalReference

from pygeoid.models._height_expansion import HeightExpansion

ELL = Ellipsoid("Oblate", "Earth", 10 * u.m, 0.2)
REF = VerticalReference("orthometric", "Test geoid", "zero-tide")
EPOCH = Epoch(2451545, scale="tt")
CONVENTION = dict(
    ellipsoid=ELL, reference=REF, frame="F", surface="signed terrain", epoch=EPOCH
)
LAT = np.array([90, 45, 0, 0, -90.0, 45])
LON = np.array([20, 30, 90, 450, -50, 30.0])
IDS = ("pole", "mid", "east", "seam", "south", "missing")
MASK = [False, False, False, False, False, True]


def expansion(coefficients, **changes):
    return HeightExpansion(
        **(
            dict(
                name="Control",
                coefficients=coefficients,
                unit=u.cm,
                normalisation="4pi",
            )
            | CONVENTION
            | changes
        )
    )


def evaluate(model, **changes):
    return model.evaluate(
        LAT * u.deg,
        LON * u.deg,
        **(
            dict(ids=IDS, missing=MASK, block_size=2, latitude_kind="geocentric")
            | CONVENTION
            | changes
        ),
    )


@pytest.mark.parametrize("constant", [-3.0, 0, 5.0])
def test_constant_is_a_height_not_a_gravity_monopole(constant):
    model = expansion(Harmonics([constant], [0]))
    result = evaluate(model)
    assert result.expansion is model and result.ids == IDS
    assert result.height.units == u.m
    np.testing.assert_array_equal(
        result.height.magnitude[:5], np.full(5, constant * 0.01)
    )
    assert np.isnan(result.height.magnitude[-1]) and result.missing.tolist() == MASK
    # Varying the geometric ellipsoid radius does not scale angular heights.
    other = Ellipsoid("Other", "Earth", 100 * u.m, 0.2)
    different = evaluate(replace(model, ellipsoid=other), ellipsoid=other)
    np.testing.assert_array_equal(different.height.magnitude, result.height.magnitude)


@pytest.mark.parametrize("kind", ["geocentric", "geodetic"])
def test_degree_one_analytic_polynomial(kind):
    model = expansion(Harmonics([3, 4, 2], [0, 0, -1]))
    phi, lam = np.deg2rad(LAT), np.deg2rad(LON)
    # Angle conversion at zero ellipsoidal height: atan2((b/a)^2 sin(phi), cos(phi)).
    psi = np.arctan2(0.8**2 * np.sin(phi), np.cos(phi)) if kind == "geodetic" else phi
    # Fully normalised first degree; no GM/r or (R/r)^n.
    expected = 0.01 * (
        3
        + np.sqrt(3)
        * (4 * np.sin(psi) + 2 * np.cos(psi) * np.cos(lam) - np.cos(psi) * np.sin(lam))
    )
    expected[-1] = np.nan
    outputs = []
    for size in (1, 2, 64):
        result = evaluate(model, latitude_kind=kind, block_size=size)
        actual = result.height.m_as(u.m)
        # ~0.1 m values: 5e-16 m permits a few dozen binary64 rounding steps
        # across independent trig, normalisation, and centimetre conversion.
        np.testing.assert_allclose(actual, expected, atol=5e-16, rtol=0)
        np.testing.assert_allclose(result.latitude.m_as(u.rad), phi, atol=2e-15, rtol=0)
        np.testing.assert_allclose(
            result.geocentric_latitude.m_as(u.rad), psi, atol=2e-15, rtol=0
        )
        np.testing.assert_allclose(
            result.longitude.m_as(u.rad), lam, atol=2e-15, rtol=0
        )
        assert result.latitude_kind == kind
        assert result.expansion.reference == REF and result.expansion.epoch == EPOCH
        assert result.missing.tolist() == MASK
        print(
            kind, size, "maximum height error (m):", np.nanmax(abs(actual - expected))
        )
        outputs.append(actual)
    for actual in outputs[1:]:
        np.testing.assert_array_equal(actual, outputs[0])
    assert outputs[0][2] == pytest.approx(outputs[0][3], abs=5e-16, rel=0)


def test_invalid_declarations_and_evaluation_mismatches():
    c = Harmonics([1], [0])
    for changes in (
        {"normalisation": "unnormalised"},
        {"normalisation": None},
        {"unit": u.m**2 / u.s**2},
        {"reference": VerticalReference("orthometric", "Test geoid", None)},
        {"frame": ""},
        {"epoch": "J2000"},
    ):
        with pytest.raises(ValueError):
            expansion(c, **changes)
    m = expansion(c)
    for changes in (
        {"frame": "Other"},
        {"reference": VerticalReference("orthometric", "Other geoid", "zero-tide")},
        {"reference": VerticalReference("orthometric", "Test geoid", "mean-tide")},
        {"ellipsoid": Ellipsoid("Other body", "Mars", 10 * u.m, 0.2)},
        {"epoch": None},
        {"surface": "Ocean surface"},
        {"latitude_kind": None},
        {"missing": [0] * 6},
        {"ids": ("same",) * 6},
        {"block_size": 0},
    ):
        with pytest.raises(ValueError):
            evaluate(m, **changes)
    with pytest.raises(ValueError):
        m.evaluate(
            [91] * u.deg,
            [0] * u.deg,
            ids=("x",),
            missing=[False],
            latitude_kind="geocentric",
            **CONVENTION,
        )
    missing = evaluate(m, missing=[True] * 6)
    assert all(missing.missing) and np.isnan(missing.height.magnitude).all()
