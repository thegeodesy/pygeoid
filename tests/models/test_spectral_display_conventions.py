"""Synthetic chart controls: degree masks are not edits to model signals."""

from dataclasses import replace
from datetime import date

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models import GravityModel
from pygeoid.models._spectrum_chart import SpectrumChart

RTOL = 2e-15
ATOL = 0.0


def _model(name, monopole, dipole, zonal, sectorial, last):
    # Fully normalised, dimensionless C00, C10, C20, S22, C40.
    # Degree three is physically zero; degree one is a nonzero gap.
    return GravityModel(
        name=name,
        body="Earth",
        frame="Synthetic body-fixed",
        tide_system="zero-tide",
        gm=8 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics(
            [monopole, dipole, 0, zonal, 0, 0, 0, 0, 0, 0, last, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, sectorial, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ),
    )


def _settings(**changes):
    return (
        dict(
            complete=True,
            as_of=date(2026, 1, 1),
            functional="variance",
            degrees=(4, 2, 0, 3),
            individual_excluded=(0,),
            difference_excluded=(2,),
            signal_basis="raw",
            variance_mode="power",
            cumulative_mode="sum",
            decimal_places=2,
        )
        | changes
    )


def _assert_values(quantity, unit, expected):
    assert quantity.units == unit
    np.testing.assert_allclose(quantity.m_as(unit), expected, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize(
    "right_name, right_terms, right_power, delta_power, "
    "displayed_total, selected_total",
    [
        (
            "Zonal changed",
            (1, 5, -1, 4, 5),
            [1, 25, 17, 0, 25],
            [1, 4, 16, 0, 9],
            [1, 1, 1, 1, 10],
            [1, 1, 17, 17, 26],
        ),
        (
            "Sectorial changed",
            (3, 1, 3, -2, 2),
            [9, 1, 13, 0, 4],
            [1, 4, 36, 0, 0],
            [1, 1, 1, 1, 1],
            [1, 1, 37, 37, 37],
        ),
    ],
)
def test_labelled_pair_masks_do_not_edit_coefficient_power(
    right_name, right_terms, right_power, delta_power, displayed_total, selected_total
):
    left = _model("Original", 2, 3, 3, 4, 2)
    right = _model(right_name, *right_terms)
    # Independent sums of squared signed C/S differences before visibility.
    # Degree zero is explicitly selected and visible on the difference curve.
    c = SpectrumChart.from_pair(left, right, **_settings())
    assert c.model_names == ("Original", right_name)
    assert (c.body, c.frame, c.tide_system) == (
        "Earth",
        "Synthetic body-fixed",
        "zero-tide",
    )
    assert c.unresolved == ()
    np.testing.assert_array_equal(c.degree, [0, 1, 2, 3, 4])
    np.testing.assert_array_equal(c.selected, [True, False, True, True, True])
    np.testing.assert_array_equal(
        c.individual_displayed, [False, False, True, True, True]
    )
    np.testing.assert_array_equal(
        c.difference_displayed, [True, False, False, True, True]
    )
    np.testing.assert_allclose(c.left_power, [4, 9, 25, 0, 4], rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(c.right_power, right_power, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(c.difference_power, delta_power, rtol=RTOL, atol=ATOL)
    _assert_values(c.left, u.dimensionless, [4, 9, 25, 0, 4])
    _assert_values(c.right, u.dimensionless, right_power)
    _assert_values(c.difference, u.dimensionless, delta_power)
    _assert_values(c.cumulative, u.dimensionless, displayed_total)

    # Revealing degree two changes the cumulative, not the full-band power.
    shown = SpectrumChart.from_pair(left, right, **_settings(difference_excluded=()))
    _assert_values(shown.cumulative, u.dimensionless, selected_total)
    np.testing.assert_array_equal(shown.difference_power, c.difference_power)
    np.testing.assert_array_equal(shown.selected, c.selected)

    # Every selected degree hidden gives an exactly zero cumulative curve;
    # self comparison is exactly zero even with the monopole displayed.
    hidden = SpectrumChart.from_pair(
        left, right, **_settings(difference_excluded=(0, 2, 3, 4))
    )
    _assert_values(hidden.cumulative, u.dimensionless, np.zeros(5))
    same = SpectrumChart.from_pair(right, right, **_settings(difference_excluded=()))
    _assert_values(same.difference, u.dimensionless, np.zeros(5))
    _assert_values(same.cumulative, u.dimensionless, np.zeros(5))


def test_single_chart_cumulative_excludes_hidden_monopole():
    left = _model("Original", 2, 3, 3, 4, 2)
    hidden = SpectrumChart.from_model(left, **_settings())
    shown = SpectrumChart.from_model(left, **_settings(individual_excluded=()))
    assert hidden.model_names == ("Original",)
    assert hidden.right is hidden.difference is hidden.difference_displayed is None
    _assert_values(hidden.cumulative, u.dimensionless, [0, 0, 25, 25, 29])
    _assert_values(shown.cumulative, u.dimensionless, [4, 4, 29, 29, 33])
    np.testing.assert_allclose(
        hidden.left_power, [4, 9, 25, 0, 4], rtol=RTOL, atol=ATOL
    )
    np.testing.assert_array_equal(hidden.left_power, shown.left_power)


def test_equatorial_reference_changes_and_uncertainties_are_not_signal():
    left = _model("Original", 2, 3, 3, 4, 2)
    right = _model("Zonal changed", 1, 5, -1, 4, 5)
    # GM/r = 2 m²/s² and R/r = 1/2.  These are synthetic reference
    # accelerations at the equator, NOT inferred normal-gravity values.
    # Reference A removes C20=3 and uses gamma=2 m/s²; reference B
    # removes C20=-1 and uses gamma=4 m/s². Shared zonals cancel in the
    # coefficient differences, while the geoid conversion halves.
    settings = _settings(
        functional="geoid",
        signal_basis="normal-residual",
        evaluation_radius=4 * u.m,
        reference="Equatorial A",
        normal_zonals={2: 3},
        normal_gravity=2 * u.m / u.s**2,
        cumulative_mode="quadrature",
    )
    a = SpectrumChart.from_pair(left, right, **settings)
    b = SpectrumChart.from_pair(
        left,
        right,
        **(
            settings
            | dict(
                reference="Equatorial B",
                normal_zonals={2: -1},
                normal_gravity=4 * u.m / u.s**2,
            )
        ),
    )
    assert a.reference == "Equatorial A" and b.reference == "Equatorial B"
    assert a.normal_zonals == ((2, 3),) and b.normal_zonals == ((2, -1),)
    _assert_values(a.left, u.m, [2, 1.5, 1, 0, 1 / 8])
    _assert_values(a.right, u.m, [1, 2.5, np.sqrt(32) / 4, 0, 5 / 16])
    _assert_values(b.left, u.m, [1, 3 / 4, np.sqrt(32) / 8, 0, 1 / 16])
    _assert_values(b.right, u.m, [1 / 2, 5 / 4, 1 / 2, 0, 5 / 32])
    _assert_values(a.difference, u.m, [1, 1, 1, 0, 3 / 16])
    _assert_values(b.difference, u.m, [1 / 2, 1 / 2, 1 / 2, 0, 3 / 32])
    _assert_values(a.cumulative, u.m, [1, 1, 1, 1, np.sqrt(265) / 16])
    _assert_values(b.cumulative, u.m, [1 / 2, 1 / 2, 1 / 2, 1 / 2, np.sqrt(265) / 32])
    np.testing.assert_array_equal(a.difference_power, b.difference_power)
    np.testing.assert_array_equal(a.left_power, b.left_power)
    np.testing.assert_array_equal(a.right_power, b.right_power)

    # Formal standard errors on an unselected degree and an excluded
    # degree are not coefficients or an inferred covariance contribution.
    sigma = Harmonics([0, 100, 0, 200, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0] * 15)
    uncertain = SpectrumChart.from_pair(
        replace(left, errors={"formal": sigma}), right, **settings
    )
    _assert_values(uncertain.left, u.m, [2, 1.5, 1, 0, 1 / 8])
    _assert_values(uncertain.difference, u.m, [1, 1, 1, 0, 3 / 16])
    _assert_values(uncertain.cumulative, u.m, [1, 1, 1, 1, np.sqrt(265) / 16])
    np.testing.assert_array_equal(uncertain.left_power, a.left_power)
    np.testing.assert_array_equal(uncertain.difference_power, a.difference_power)


def test_exclusion_must_belong_to_selected_degrees():
    left = _model("Original", 2, 3, 3, 4, 2)
    right = _model("Zonal changed", 1, 5, -1, 4, 5)
    with pytest.raises(ValueError, match="Invalid display degree set"):
        SpectrumChart.from_pair(left, right, **_settings(difference_excluded=(1,)))
