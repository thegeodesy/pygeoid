from math import pi

import numpy as np
import pytest
from thegeodesy import u

from pygeoid.models._water_mass_budget import _WaterMassBudget

D = u.kg / u.m**3


def budget(heights, areas, fractions, missing, **kwargs):
    options = dict(
        density=1000 * D,
        cell_ids=("a", "b", "c", "d"),
        source="synthetic",
        density_identity="declared",
        body="B",
        frame="F",
        epoch="static",
    )
    options.update(kwargs)
    return _WaterMassBudget.from_samples(heights, areas, fractions, missing, **options)


def test_uniform_sphere_and_units():
    radius = 2e3
    # Four equal-area spherical cells: each is a quarter of 4*pi*R².
    cell = pi * radius**2
    result = budget([25] * 4 * u.cm, [cell / 1e6] * 4 * u.km**2, [1] * 4, [False] * 4)
    assert result.mass.m_as(u.kg) == pytest.approx(
        1000 * 0.25 * 4 * pi * radius**2, rel=3e-15
    )
    assert result.covered_area.m_as(u.m**2) == pytest.approx(
        4 * pi * radius**2, rel=3e-15
    )
    assert result.coverage == 1
    assert result.observed_cells == (True,) * 4


def test_partial_signed_support_and_observed_zero():
    result = budget(
        [2, -1, np.nan, 0] * u.m,
        [10, 20, 30, 40] * u.m**2,
        [0.5, 0.25, 0.5, 0.25],
        [False, False, True, False],
        density=1 * u.g / u.cm**3,
    )
    assert result.mass.m_as(u.kg) == pytest.approx(5000, rel=3e-15)
    assert result.covered_area.m_as(u.m**2) == 20
    assert result.requested_area.m_as(u.m**2) == 35
    assert result.coverage == pytest.approx(4 / 7, rel=2e-15)
    assert result.observed_cells == (True, True, False, True)
    assert result.cell_ids == ("a", "b", "c", "d")
    assert result.density_identity == "declared"


def test_no_coverage_differs_from_observed_zero():
    a = [1] * 4 * u.m**2
    gap = budget([np.nan] * 4 * u.m, a, [1] * 4, [True] * 4)
    zero = budget([0] * 4 * u.m, a, [1] * 4, [False] * 4)
    assert gap.mass is None and gap.covered_area.m_as(u.m**2) == 0
    assert zero.mass.m_as(u.kg) == 0 and zero.covered_area.m_as(u.m**2) == 4


@pytest.mark.parametrize(
    "change",
    [
        {"fractions": [1, 1, 1, 1.1]},
        {"missing": [False, False, True]},
        {"density": 0 * D},
        {"density": 1 * u.m},
        {"cell_ids": ("a", "b", "c", "a")},
        {"heights": [1, 1, np.nan, 1] * u.m},
    ],
)
def test_invalid_declarations(change):
    args = dict(
        heights=[1] * 4 * u.m,
        areas=[1] * 4 * u.m**2,
        fractions=[1] * 4,
        missing=[False] * 4,
    )
    args.update(change)
    with pytest.raises((TypeError, ValueError)):
        budget(**args)


def test_small_signed_mass_survives_opposite_large_cells():
    # One metre of water remains over one square metre after cancellation.
    heights = [2.0**54, 1.0, -(2.0**54), 0.0] * u.m
    record = budget(heights, [1] * 4 * u.m**2, [1] * 4, [False] * 4)
    assert record.mass.m_as(u.kg) == 1000.0
