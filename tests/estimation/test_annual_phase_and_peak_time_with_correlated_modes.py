from datetime import datetime, timedelta
from uuid import UUID

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.metrology import Quantity, Source

from pygeoid.estimation._annual_phase import _annual_phase
from pygeoid.estimation._annual_trend import _annual_trend

PERIOD = 365.25 * u.day


def _mode(q, source):
    return float(q.responses[source].toarray()[0, 0])


def test_correlated_signed_phase_and_peak_date():
    common = Source("common", True, UUID(int=1))
    other = Source("other", True, UUID(int=2))
    unknown = Source("unknown", False, UUID(int=3))
    s = Quantity.from_responses(
        3 * u.mm, {common: [[2.0]], other: [[0.5]], unknown: [[1.0]]}
    )
    # Different display unit for C, same declared source basis.
    c = Quantity.from_responses(
        0.004 * u.m, {common: [[-0.001]], other: [[0.0005]], unknown: [[0.003]]}
    )
    ref = datetime(2020, 1, 1)
    r = _annual_phase(s, c, period=PERIOD, reference=ref)
    phi = np.arctan2(4.0, 3.0)
    expected = (np.pi / 2 - phi) / (2 * np.pi) * 365.25
    assert r.amplitude.m_as(u.mm) == 5
    assert r.phase.nominal.m_as(u.rad) == pytest.approx(phi, abs=2e-15, rel=0)
    assert r.peak_offset.nominal.m_as(u.day) == pytest.approx(
        expected, abs=2e-13, rel=0
    )
    assert r.peak_epoch == ref + timedelta(days=expected)
    for source, ds, dc in ((common, 2.0, -1.0), (other, 0.5, 0.5), (unknown, 1.0, 3.0)):
        dphi = (-4 * ds + 3 * dc) / 25
        dtime = -365.25 / (2 * np.pi) * dphi
        damp = (3 * ds + 4 * dc) / 5
        assert _mode(r.amplitude_measurement, source) == pytest.approx(
            damp, abs=2e-15, rel=0
        )
        assert _mode(r.phase, source) == pytest.approx(dphi, abs=2e-15, rel=0)
        assert _mode(r.peak_offset, source) == pytest.approx(dtime, abs=2e-13, rel=0)
        # Independent central perturbation of two correlated coefficients;
        # interior phase far from the circular branch.
        h = 1e-5

        def peak(eps):
            return (
                (np.pi / 2 - np.arctan2(4 + eps * dc, 3 + eps * ds))
                / (2 * np.pi)
                * 365.25
            )

        fd = (peak(h) - peak(-h)) / (2 * h)
        assert _mode(r.peak_offset, source) == pytest.approx(fd, abs=3e-9, rel=0)
    assert not unknown.known and unknown in r.peak_offset.responses
    cov = r.phase.covariance(r.peak_offset, known_only=True)
    expected_cov = (
        -365.25
        / (2 * np.pi)
        * (((-4 * 2 - 3) / 25) ** 2 + ((-4 * 0.5 + 3 * 0.5) / 25) ** 2)
    )
    assert cov.m_as(u.rad * u.day) == pytest.approx(expected_cov, abs=2e-13, rel=0)
    with pytest.raises(ValueError, match="Unknown covariance"):
        r.phase.covariance(r.peak_offset)


@pytest.mark.parametrize(
    "s,c,offset", [(1, 0, 0.25), (0, 1, 0), (-1, 0, 0.75), (0, -1, 0.5)]
)
def test_quadrants_and_wrap(s, c, offset):
    r = _annual_phase(s * u.m, c * u.m, period=PERIOD, reference=10 * u.day)
    assert r.peak_offset.nominal.m_as(u.day) == pytest.approx(
        offset * 365.25, rel=0, abs=2e-13
    )
    assert r.peak_epoch.nominal.m_as(u.day) == pytest.approx(
        10 + offset * 365.25, rel=0, abs=2e-13
    )
    # Signed sine just either side of the zero-offset wrap.
    a = _annual_phase(1e-7 * u.m, 1 * u.m, period=PERIOD, reference=0 * u.day)
    b = _annual_phase(-1e-7 * u.m, 1 * u.m, period=PERIOD, reference=0 * u.day)
    assert 0 < a.peak_offset.nominal.m_as(u.day) < 1e-4
    assert 365.25 - 1e-4 < b.peak_offset.nominal.m_as(u.day) < 365.25


def test_reepoching_invariance_with_shared_modes():
    source = Source("shared", True, UUID(int=4))
    s = Quantity.from_responses(3 * u.cm, {source: [[0.4]]})
    c = Quantity.from_responses(-4 * u.cm, {source: [[0.3]]})
    ref = 20 * u.day
    a = _annual_phase(s, c, period=PERIOD, reference=ref)
    delta = 365.25 / 3
    theta = 2 * np.pi * delta / 365.25
    # Independent basis rotation for moving the time origin forwards.
    sp = s * np.cos(theta) - c * np.sin(theta)
    cp = s * np.sin(theta) + c * np.cos(theta)
    b = _annual_phase(sp, cp, period=PERIOD, reference=ref + delta * u.day)
    phase_change = b.phase.nominal.m_as(u.rad) - a.phase.nominal.m_as(u.rad) - theta
    assert np.remainder(phase_change + np.pi, 2 * np.pi) - np.pi == pytest.approx(
        0, abs=2e-15
    )
    dt = (b.peak_epoch.nominal - a.peak_epoch.nominal).m_as(u.day)
    assert dt / 365.25 == pytest.approx(round(dt / 365.25), abs=2e-15)
    assert _mode(a.phase, source) == pytest.approx(_mode(b.phase, source), abs=2e-15)
    assert _mode(a.peak_epoch, source) == pytest.approx(
        _mode(b.peak_epoch, source), abs=2e-13
    )
    assert a.amplitude.m_as(u.cm) == pytest.approx(b.amplitude.m_as(u.cm), abs=2e-15)


def test_existing_fit_convention_and_zero_unresolved_invalid():
    t = np.array([0, 21, 75, 130, 180, 243, 290, 360, 430, 500, 600.0])
    phase = 2 * np.pi * t / 365.25
    y = 2 + 0.1 * t / 365.25 + 3 * np.sin(phase) + 4 * np.cos(phase)
    fit, unit, _, formal_phase = _annual_trend(
        t * u.day,
        y * u.mm,
        origin=0 * u.day,
        weights=np.full(t.shape, 100.0),
        valid=np.ones(t.shape, bool),
    )
    s, c = fit.parameters[2:] * unit
    r = _annual_phase(
        s, c, period=PERIOD, reference=0 * u.day, resolved=formal_phase is not None
    )
    assert r.phase.nominal.m_as(u.rad) == pytest.approx(
        formal_phase.m_as(u.rad), abs=2e-15
    )
    zero = _annual_phase(
        Quantity(0 * u.mm, uncertainty=1),
        0 * u.mm,
        period=PERIOD,
        reference=datetime(2020, 1, 1),
    )
    assert zero.amplitude.magnitude == 0 and zero.amplitude_measurement is None
    assert zero.phase is zero.peak_offset is zero.peak_epoch is None
    unresolved = _annual_phase(s, c, period=PERIOD, reference=0 * u.day, resolved=False)
    assert unresolved.amplitude_measurement is not None and unresolved.phase is None
    assert unresolved.peak_offset is unresolved.peak_epoch is None
    for kwargs in (
        {"period": 0 * u.day},
        {"period": -1 * u.day},
        {"period": 1 * u.m},
        {"reference": 1 * u.m},
        {"reference": datetime(2020, 1, 1, fold=1)},
        {"reference": 1e30 * u.day},
        {"resolved": 1},
    ):
        opts = dict(period=PERIOD, reference=0 * u.day) | kwargs
        with pytest.raises((ValueError, TypeError)):
            _annual_phase(1 * u.m, 0 * u.m, **opts)
    with pytest.raises(ValueError):
        _annual_phase([1] * u.m, 0 * u.m, period=PERIOD, reference=0 * u.day)
    with pytest.raises(ValueError):
        _annual_phase(1 * u.m, 0 * u.s, period=PERIOD, reference=0 * u.day)


def test_explicit_nonannual_period_and_reference_units():
    r = _annual_phase(1 * u.m, 0 * u.m, period=10 * u.s, reference=1 * u.minute)
    assert r.peak_offset.nominal.m_as(u.s) == 2.5
    assert r.peak_epoch.nominal.m_as(u.s) == 62.5


def test_peak_just_after_the_reference():
    # atan(1e-16) differs from 1e-16 by less than 4e-49 radians.
    result = _annual_phase(
        1e-16 * u.m, 1 * u.m, period=2 * np.pi * u.day, reference=0 * u.day
    )
    assert result.peak_offset.nominal.m_as(u.day) == pytest.approx(
        1e-16, rel=4e-16, abs=0
    )
