"""Signed sinusoidal phase and peak epoch for a declared period."""

from datetime import datetime, timedelta
from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import Quantity, magnitude_in, propagate


def _scalar(value, unit):
    if not isinstance(value, u.Quantity):
        raise TypeError("Expected explicit exact scalar units")
    raw = magnitude_in(value, unit)
    if (
        np.ma.isMaskedArray(raw)
        or np.ndim(raw)
        or np.asarray(raw).dtype.kind not in "fiu"
        or not np.isfinite(raw)
    ):
        raise ValueError("Expected a finite real scalar")
    result = float(raw)
    if not np.isfinite(result):
        raise ValueError("Scalar exceeds binary64 range")
    return result


def _measurement(value):
    if isinstance(value, u.Quantity):
        value = Quantity.exact(value)
    if not isinstance(value, Quantity) or value.nominal.ndim:
        raise ValueError("Expected scalar sine and cosine estimates")
    return value


class _AnnualPhase(NamedTuple):
    amplitude: u.Quantity
    amplitude_measurement: Quantity | None
    phase: Quantity | None
    peak_offset: Quantity | None
    peak_epoch: datetime | Quantity | None
    period: u.Quantity
    reference: datetime | u.Quantity


def _annual_phase(sine, cosine, *, period, reference, resolved=True):
    r"""Convert an existing sinusoid to phase and next peak.

    Parameters
    ----------
    sine, cosine : Quantity or pint.Quantity
        Scalar coefficients S, C, with compatible physical units and optional
        shared signed source identities, for S sin(theta) + C cos(theta).
        Pint quantities explicitly declare exact estimates.
    period : pint.Quantity
        Exact positive scalar duration, with time units. No default year.
    reference : datetime or pint.Quantity
        Explicit phase origin, either naive civil datetime (days of 86400 s)
        or exact elapsed-time coordinate on a caller-specified common scale.
    resolved : bool, optional
        False preserves a caller-declared unresolved phase, for example the
        existing annual fit's resolution criterion. True computes geometric
        phase for nonzero amplitude; no statistical resolution is inferred.

    Returns
    -------
    _AnnualPhase
        Nominal amplitude in the sine estimate's original unit, optional
        amplitude measurement, phase in radians (existing sin convention),
        measured peak offset in period units in [0, period), and peak epoch.
        For elapsed reference the peak epoch is a time measurement; for civil
        reference it is a naive datetime rounded to microseconds, whose
        signed timing responses are retained in peak_offset. The reference
        and period are exact. At zero amplitude phase, peak and amplitude
        derivative are undefined (None); a nonzero unresolved amplitude
        retains its amplitude measurement but no phase or peak.

    Notes
    -----
    Use phi=atan2(C,S) as in _annual_trend, so the sinusoid is
    A*sin(theta+phi). Peak when theta+phi=pi/2 mod 2*pi.
    Local signed derivatives are dA=(S*dS+C*dC)/A and
    dphi=(-C*dS+S*dC)/A**2. Peak-time derivative is
    -period/(2*pi)*dphi. Shared source paths combine before uncertainty.
    These are local circular derivatives; uncertainty across a branch cut
    is not a single globally linear phase/date distribution. Only the
    harmonic maximum, not the maximum of a simultaneous trend, is returned.
    No calendar UTC/timescale conversion or annual fit is performed.

    Examples
    --------
    >>> r = _annual_phase(1*u.m, 0*u.m, period=20*u.day, reference=10*u.day)
    >>> float(r.peak_epoch.nominal.m_as(u.day))
    15.0
    >>> _annual_phase(0*u.m, 0*u.m, period=20*u.day, reference=10*u.day).phase is None
    True
    """
    if type(resolved) is not bool:
        raise ValueError("Expected explicit Boolean phase resolution")
    if not isinstance(period, u.Quantity):
        raise TypeError("Expected a unitful exact period")
    p = _scalar(period, period.units)
    # Require time dimension even when zero amplitude would withhold phase.
    seconds = _scalar(period, u.s)
    if p <= 0 or seconds <= 0:
        raise ValueError("Expected positive period")
    civil = isinstance(reference, datetime)
    if civil:
        if reference.tzinfo is not None or reference.fold:
            raise ValueError("Expected unambiguous naive civil reference")
    else:
        _scalar(reference, period.units)

    s = _measurement(sine)
    unit = s.original_unit
    s, c = s.to(unit), _measurement(cosine).to(unit)
    x, y = float(s.nominal.magnitude), float(c.nominal.magnitude)
    amplitude = float(np.hypot(x, y))
    if not np.isfinite(amplitude):
        raise ValueError("Unrepresentable annual amplitude")
    nominal = amplitude * unit
    if amplitude == 0:
        return _AnnualPhase(nominal, None, None, None, None, period, reference)
    a, b = x / amplitude, y / amplitude
    amp = propagate(nominal, (s, [[a]]), (c, [[b]]))
    if not resolved:
        return _AnnualPhase(nominal, amp, None, None, None, period, reference)

    phi = float(np.arctan2(y, x))
    derivatives = -b / amplitude, a / amplitude
    if not np.isfinite(derivatives).all():
        raise ValueError("Unrepresentable phase sensitivities")
    phase = propagate(phi * u.rad, (s, [[derivatives[0]]]), (c, [[derivatives[1]]]))
    # Compute the peak angle directly. Subtracting phi from pi/2
    # loses a small positive offset when the cosine term dominates.
    turn = (np.arctan2(x, y) % (2 * np.pi)) / (2 * np.pi)
    # Floating remainder at an offset immediately before the cut may round
    # to one full turn. The endpoint denotes the same circular phase as zero.
    offset = (p * turn) % p
    if not np.isfinite(offset):
        raise ValueError("Unrepresentable peak offset")
    peak = propagate(offset * period.units, (phase, [[-p / (2 * np.pi)]]))
    if civil:
        try:
            epoch = reference + timedelta(seconds=float(peak.nominal.m_as(u.s)))
        except OverflowError as exc:
            raise ValueError("Peak date outside civil datetime range") from exc
    else:
        epoch = peak + reference
        if offset and epoch.nominal.m_as(period.units) == reference.m_as(period.units):
            raise ValueError("Peak offset below elapsed epoch precision")
    return _AnnualPhase(nominal, amp, phase, peak, epoch, period, reference)
