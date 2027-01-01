from decimal import Decimal, localcontext

import numpy as np
import pytest

from pygeoid import u
from pygeoid.models._height_anomaly import _height_anomaly, _locate_telluroid

POT = u.m**2 / u.s**2
R = 6e6
GM = 3.6e14


def normal(height):
    return (GM / (R + height.m_as(u.m))) * POT


def locate(w, **kwargs):
    params = dict(
        bracket=(-100 * u.m, 20000 * u.m),
        height_tol=1e-5 * u.m,
        potential_tol=1e-4 * POT,
    )
    return _locate_telluroid(normal, 1200 * u.m, w * POT, **(params | kwargs))


@pytest.mark.parametrize("w", [60_000_000, 59_900_000])
def test_spherical_analytic(w):
    # Independently invert U(h)=GM/(R+h) using decimal arithmetic.
    with localcontext() as ctx:
        ctx.prec = 50
        expected = float(Decimal("3.6e14") / Decimal(w) - Decimal("6000000"))
    answer = locate(w)
    assert answer.height_q.m_as(u.m) == pytest.approx(expected, abs=1e-5, rel=0)
    assert answer.height_anomaly.m_as(u.m) == pytest.approx(
        1200 - expected, abs=1e-5, rel=0
    )
    assert abs(answer.residual.m_as(POT)) <= 1e-4
    assert answer.residual == normal(answer.height_q) - w * POT
    hp = 1200 * u.m
    approximate = _height_anomaly(
        w * POT - normal(hp), GM / (R + 1200) ** 2 * u.m / u.s**2
    )
    assert abs((answer.height_anomaly - approximate.total).m_as(u.m)) > 0.1


def test_exact_boundary_and_units():
    answer = locate(60_000_000, bracket=(0 * u.km, 2 * u.km))
    assert answer.height_q == 0 * u.m
    assert answer.height_anomaly == 1200 * u.m
    assert answer.residual == 0 * POT


@pytest.mark.parametrize(
    "kwargs",
    [
        {"bracket": (1 * u.m, 2 * u.m)},
        {"bracket": (2 * u.m, 1 * u.m)},
        {"bracket": (0 * u.m, np.inf * u.m)},
        {"height_tol": 0 * u.m},
        {"potential_tol": np.nan * POT},
        {"height_tol": np.ones(2) * u.m},
    ],
)
def test_invalid_bracket_tolerances(kwargs):
    with pytest.raises(ValueError):
        locate(60_000_000, **kwargs)


@pytest.mark.parametrize(
    "callback",
    [
        lambda h: 1 * POT,
        lambda h: h.m_as(u.m) * POT,
        lambda h: (0 if h.m_as(u.m) == 0 else 3 - h.m_as(u.m)) * POT,
        lambda h: np.nan * POT,
    ],
)
def test_ambiguous_or_nonfinite_support(callback):
    with pytest.raises(ValueError):
        _locate_telluroid(
            callback,
            0 * u.m,
            2 * POT,
            bracket=(-1 * u.m, 1 * u.m),
            height_tol=1e-5 * u.m,
            potential_tol=1e-5 * POT,
        )


def test_residual_not_satisfied_by_narrow_bracket():
    # Strict decrease with a jump: the desired potential has no root.
    def discontinuous(height):
        h = height.m_as(u.m)
        return (-h + (1 if h < 0 else -1)) * POT

    with pytest.raises(ValueError):
        _locate_telluroid(
            discontinuous,
            0 * u.m,
            0 * POT,
            bracket=(-1 * u.m, 1 * u.m),
            height_tol=1e-5 * u.m,
            potential_tol=1e-5 * POT,
        )
