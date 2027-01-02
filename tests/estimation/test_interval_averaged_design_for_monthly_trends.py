from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from scipy.integrate import quad
from thegeodesy import u
from thegeodesy.analysis import RankError

from pygeoid.estimation._exposure_fit import _averaged_design, _exposure_fit

REF = datetime(2020, 1, 1)
SCALE = "civil_86400s"
P = 365.25


def windows(*rows):
    return tuple(
        tuple((REF + timedelta(days=a), REF + timedelta(days=b)) for a, b in row)
        for row in rows
    )


def test_analytic_fragments_full_year_and_leap_day():
    months = ((2020, 4), (2020, 1), (2019, 12), (2021, 1), (2020, 3))
    arcs = windows(
        [(0, P / 4), (P / 2, P)],
        [(0, P / 4)],
        [(-P / 4, 0)],
        [(0, P)],
        [(0, 60)],
    )
    result = _averaged_design(months, arcs, reference=REF, time_scale=SCALE)
    assert result.months == months and result.windows == arcs
    assert result.reference == REF and result.time_scale == SCALE
    assert arcs[-1][0][1] == datetime(2020, 3, 1)
    expected = [
        [1, 13 / 24, -2 / (3 * np.pi), 2 / (3 * np.pi)],
        [1, 1 / 8, 2 / np.pi, 2 / np.pi],
        [1, -1 / 8, -2 / np.pi, 2 / np.pi],
        [1, 1 / 2, 0, 0],
        [
            1,
            30 / P,
            (1 - np.cos(2 * np.pi * 60 / P)) / (2 * np.pi * 60 / P),
            np.sin(2 * np.pi * 60 / P) / (2 * np.pi * 60 / P),
        ],
    ]
    np.testing.assert_allclose(result.matrix, expected, rtol=0, atol=2e-15)
    # Adjacent intervals and unsorted fragments preserve the caller's support.
    split = windows([(10, 30), (0, 10)])
    joined = windows([(0, 30)])
    a = _averaged_design(months[:1], split, reference=REF, time_scale=SCALE)
    b = _averaged_design(months[:1], joined, reference=REF, time_scale=SCALE)
    assert a.windows == split
    np.testing.assert_allclose(a.matrix, b.matrix, rtol=0, atol=2e-15)


ROWS = [
    [(-20, 7), (20, 65)],
    [(70, 88)],
    [(125, 169), (173, 240)],
    [(286, 315)],
    [(343, 355), (360, 400)],
    [(469, 514)],
    [(561, 602)],
]
MONTHS = (
    (2019, 12),
    (2020, 3),
    (2020, 5),
    (2020, 10),
    (2020, 12),
    (2021, 4),
    (2021, 8),
)
ARCS = windows(*ROWS)


def independent_design():
    functions = (
        lambda d: 1,
        lambda d: d / P,
        lambda d: np.sin(2 * np.pi * d / P),
        lambda d: np.cos(2 * np.pi * d / P),
    )
    return np.array(
        [
            [
                sum(quad(f, a, b)[0] for a, b in row) / sum(b - a for a, b in row)
                for f in functions
            ]
            for row in ROWS
        ]
    )


def test_fit_correlated_labelled_observations_and_midpoint_bias():
    design = independent_design()
    beta = np.array([2.0, -3.0, 4.0, -5.0])
    y = design @ beta
    covariance = np.diag(np.arange(1.0, 8.0)) + 0.2 * np.ones((7, 7))
    kw = dict(reference=REF, time_scale=SCALE, covariance=covariance * 1e-6 * u.m**2)
    answer = _exposure_fit(MONTHS, ARCS, y * u.mm, **kw)
    assert answer.design.months == MONTHS
    assert answer.design.windows == ARCS
    assert answer.parameter_units == (u.mm, u.mm / u.year, u.mm, u.mm)
    np.testing.assert_allclose(answer.design.matrix, design, rtol=0, atol=2e-14)
    np.testing.assert_allclose(answer.adjustment.parameters, beta, rtol=0, atol=3e-12)
    precision = np.linalg.inv(covariance)
    expected_cov = np.linalg.inv(design.T @ precision @ design)
    gain = expected_cov @ design.T @ precision
    np.testing.assert_allclose(
        answer.adjustment.covariance, expected_cov, atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(answer.adjustment.gain, gain, atol=1e-12, rtol=0)
    np.testing.assert_allclose(answer.adjustment.residuals, 0, atol=3e-12, rtol=0)
    # A valid observed zero is retained, not skipped or converted to a gap.
    y[1] = 0
    perturbed = _exposure_fit(MONTHS, ARCS, y * u.mm, **kw)
    np.testing.assert_allclose(
        perturbed.adjustment.parameters, gain @ y, atol=3e-12, rtol=0
    )
    assert perturbed.design.months == MONTHS
    assert perturbed.adjustment.degrees_of_freedom == 3
    mid = design[:, 1]
    point = np.column_stack(
        [np.ones(7), mid, np.sin(2 * np.pi * mid), np.cos(2 * np.pi * mid)]
    )
    weighted = np.linalg.solve(np.linalg.cholesky(covariance), point)
    naive = np.linalg.lstsq(
        weighted,
        np.linalg.solve(np.linalg.cholesky(covariance), design @ beta),
        rcond=None,
    )[0]
    assert np.max(abs(naive - beta)) > 0.01


@pytest.mark.parametrize(
    "months,arcs",
    [
        (MONTHS[:2], ARCS[:1]),
        ((MONTHS[0], MONTHS[0]), ARCS[:2]),
        (((2020, 13),), ARCS[:1]),
        (MONTHS[:1], ((),)),
        (MONTHS[:1], windows([(1, 1)])),
        (MONTHS[:1], windows([(2, 1)])),
        (MONTHS[:1], windows([(1, 3), (2, 4)])),
        (MONTHS[:1], (((REF.replace(tzinfo=UTC), REF),),)),
        (MONTHS[:1], (((REF.replace(fold=1), REF + timedelta(days=1)),),)),
    ],
)
def test_invalid_support(months, arcs):
    with pytest.raises(ValueError):
        _averaged_design(months, arcs, reference=REF, time_scale=SCALE)


def test_invalid_scale_origin_and_covariance():
    with pytest.raises(ValueError):
        _averaged_design(MONTHS, ARCS, reference=REF, time_scale="UTC")
    with pytest.raises(ValueError):
        _averaged_design(
            MONTHS, ARCS, reference=REF.replace(tzinfo=UTC), time_scale=SCALE
        )
    kw = dict(reference=REF, time_scale=SCALE)
    y = np.ones(7) * u.mm
    c = np.eye(7)
    asymmetric = c.copy()
    asymmetric[0, 1] = 0.5
    negative = c.copy()
    negative[0, 0] = -1
    for covariance in (
        c,
        c * u.mm,
        c[:6] * u.mm**2,
        asymmetric * u.mm**2,
        negative * u.mm**2,
        np.zeros_like(c) * u.mm**2,
    ):
        with pytest.raises((ValueError, TypeError)):
            _exposure_fit(MONTHS, ARCS, y, covariance=covariance, **kw)
    y[0] = np.nan * u.mm
    with pytest.raises(ValueError):
        _exposure_fit(MONTHS, ARCS, y, covariance=c * u.mm**2, **kw)
    with pytest.raises(RankError):
        _exposure_fit(
            MONTHS,
            windows(*([[(0, P)]] * 7)),
            np.ones(7) * u.mm,
            covariance=c * u.mm**2,
            **kw,
        )


def test_short_arc_and_phase_reference_shift():
    microsecond = timedelta(microseconds=1)
    result = _averaged_design(
        MONTHS[:1], (((REF - microsecond, REF),),), reference=REF, time_scale=SCALE
    )
    tiny = 1e-6 / (P * 86400)
    np.testing.assert_allclose(
        result.matrix[0], [1, -tiny / 2, -np.pi * tiny, 1], rtol=0, atol=1e-27
    )
    beta = np.array([2, -3, 4, -5])
    y = independent_design() @ beta
    shifted = _exposure_fit(
        MONTHS,
        ARCS,
        y * u.mm,
        reference=REF + timedelta(days=P / 4),
        time_scale=SCALE,
        covariance=np.eye(7) * u.mm**2,
    )
    np.testing.assert_allclose(
        shifted.adjustment.parameters, [2 - 3 / 4, -3, 5, 4], rtol=0, atol=3e-12
    )
