"""A dated annual and secular trend estimate with shared fit uncertainty."""

from dataclasses import dataclass
from datetime import datetime

import numpy as np
from thegeodesy import u
from thegeodesy.analysis import LinearAdjustment
from thegeodesy.metrology import Quantity, Source, propagate

from ._annual_phase import _annual_phase
from ._annual_trend import _dated_trend
from ._interval_covariance import _ordered

_DAYS_PER_YEAR = 365.25


@dataclass(frozen=True, slots=True)
class SeasonalTrend:
    r"""Fit and predict a constant, secular rate and annual harmonic.

    Parameters
    ----------
    months : tuple of (int, int)
        Original unique month labels in observation order.
    epochs, windows : tuple
        Actual naive civil observing epochs and corresponding half-open
        coverage intervals, not inferred calendar midpoints.
    reference : datetime
        Explicit naive civil epoch at which elapsed time and annual phase
        are zero.
    valid : tuple of bool
        Original row eligibility mask; True means retained in the fit.
    adjustment : LinearAdjustment
        Existing four-parameter weighted adjustment. Its numerical
        coordinates are in the observation unit for constant, sine and
        cosine, and observation unit per Julian year for the rate.
    parameters : tuple of Quantity
        Measured constant, rate, sine and cosine, in that order, sharing
        the same independent observation error directions.
    amplitude : pint.Quantity
        Nominal nonnegative harmonic amplitude.
    amplitude_measurement : Quantity or None
        Local linearised amplitude estimate with uncertainty, or None
        when the harmonic direction is below numerical resolution.
    phase, peak_offset : Quantity or None
        Measured sine-convention phase in radians and next harmonic-peak
        elapsed time in days relative to the reference, withheld for
        an unresolved phase.

    Notes
    -----
    Construct using :meth:`fit`. With elapsed time t in Julian years
    (exactly 365.25 days of 86400 seconds each), the model is

    .. math::

        y(t) = a + bt + S\sin(2\pi t) + C\cos(2\pi t).

    The fit is to instantaneous values at the supplied epochs, not
    interval averages. Windows only declare coverage. Dates are naive
    Gregorian civil timestamps without leap seconds; no conversion
    between time scales is implied. The phase convention is
    :math:`\phi=\operatorname{atan2}(C,S)` for
    :math:`A\sin(2\pi t+\phi)`. The peak is that of the harmonic,
    not of the sum with the linear trend.

    The supplied weights are absolute inverse observation variances;
    the fit covariance is not multiplied by residual variance.
    Uncertainties of amplitudes and phases are local linearised
    uncertainties, not globally valid near an unresolved harmonic.
    The phase resolution threshold is inherited from the dated estimator.
    Missing months are neither interpolated nor assigned zero values.
    This is a fit to any explicitly supplied series, not a reconstruction
    or default selection of a historical 2002–2015 product.

    Examples
    --------
    >>> from datetime import datetime, timedelta
    >>> import numpy as np
    >>> from thegeodesy import u
    >>> from pygeoid.estimation import SeasonalTrend
    >>> ref = datetime(2020, 1, 1)
    >>> dates = [ref + timedelta(days=i*365.25/4) for i in range(8)]
    >>> t = np.arange(8)/4
    >>> y = (5 + 2*t + 3*np.sin(2*np.pi*t))*u.cm
    >>> fit = SeasonalTrend.fit(
    ...     [(d.year, d.month) for d in dates], dates, y,
    ...     reference=ref, windows=[(d, d+timedelta(days=1)) for d in dates],
    ...     weights=np.full(8, 100.0), valid=[True]*8)
    >>> round(float(fit.rate.nominal.m_as(u.cm/u.year)), 12)
    2.0
    >>> round(float(fit.predict([ref]).nominal.m_as(u.cm)[0]), 12)
    5.0
    """

    months: tuple
    epochs: tuple
    windows: tuple
    reference: datetime
    valid: tuple
    adjustment: LinearAdjustment
    parameters: tuple
    amplitude: u.Quantity
    amplitude_measurement: Quantity | None
    phase: Quantity | None
    peak_offset: Quantity | None

    @classmethod
    def fit(cls, months, epochs, observations, *, reference, weights, valid, windows):
        """Adjust a labelled, irregularly dated scalar series.

        Parameters
        ----------
        months, epochs : ordered iterables
            Unique (year, month) labels and actual naive civil datetimes,
            in the same order as the observations. Labels need not contain
            the effective epochs.
        observations : pint.Quantity
            One scalar per label, with explicit physical units; inactive
            rows may contain NaN.
        reference : datetime
            Explicit naive civil origin of the trend and harmonic phase.
        weights : array-like
            Numerical absolute inverse variance in squared observation
            magnitude units, positive and finite on active rows.
        valid : array-like of bool
            True for retained observations; False for excluded values.
        windows : ordered iterable of pairs of datetime
            One half-open observing interval per label; its epoch must
            belong to that interval even if the observation is inactive.

        Returns
        -------
        SeasonalTrend
            Adjusted parameters, covariance and dated support. Insufficient
            support or a rank-deficient four-parameter design raises an
            exception from the underlying estimator.
        """
        dated = _dated_trend(
            _ordered(months),
            _ordered(epochs),
            observations,
            reference=reference,
            weights=weights,
            valid=valid,
            windows=tuple(_ordered(w) for w in _ordered(windows)),
        )
        months, epochs, windows, reference, (fit, unit, mask, formal_phase) = dated

        # Propagate each independent standard observation error through the
        # existing weighted adjustment gain. One fit has its own source;
        # coefficient and prediction covariances within it retain that identity.
        response = fit.gain / np.sqrt(np.asarray(weights, dtype=float)[mask])
        source = Source("Seasonal trend observation errors", known=True)
        units = (unit, unit / u.year, unit, unit)
        parameters = tuple(
            Quantity.from_responses(value * parameter_unit, {source: row[None, :]})
            for value, parameter_unit, row in zip(
                fit.parameters, units, response, strict=True
            )
        )
        harmonic = _annual_phase(
            parameters[2],
            parameters[3],
            period=_DAYS_PER_YEAR * u.day,
            reference=0 * u.day,
            resolved=formal_phase is not None,
        )
        # Match the numerical resolution margin of the dated annual fit:
        # round-off in the constant and rate must not create a direction
        # for the amplitude derivative of an otherwise zero harmonic.
        resolution = (
            8
            * np.finfo(float).eps
            * np.linalg.norm(
                np.abs(fit.gain[2:]) @ np.abs(observations.magnitude[mask])
            )
        )
        amplitude_measurement = (
            harmonic.amplitude_measurement
            if harmonic.amplitude.m_as(unit) > resolution
            else None
        )
        return cls(
            months,
            epochs,
            windows,
            reference,
            tuple(bool(v) for v in mask),
            fit,
            parameters,
            harmonic.amplitude,
            amplitude_measurement,
            harmonic.phase,
            harmonic.peak_offset,
        )

    @property
    def intercept(self):
        """Measured constant term at the declared trend origin."""
        return self.parameters[0]

    @property
    def rate(self):
        """Measured secular rate per 365.25 elapsed days."""
        return self.parameters[1]

    @property
    def sine(self):
        """Measured annual sine coefficient."""
        return self.parameters[2]

    @property
    def cosine(self):
        """Measured annual cosine coefficient."""
        return self.parameters[3]

    @property
    def parameter_units(self):
        """Units of the numerical adjustment's ordered parameter coordinates."""
        return tuple(parameter.original_unit for parameter in self.parameters)

    def predict(self, epochs):
        """Predict the fitted mean with propagated parameter uncertainty.

        Parameters
        ----------
        epochs : datetime or ordered iterable of datetime
            Explicit naive civil dates, in caller order, including dates
            outside the observed range if requested. No observation windows
            are inferred and no future measurement noise is added.

        Returns
        -------
        Quantity
            Scalar or vector prediction in the observation unit. Covariance
            between predictions and with fitted parameters is available via
            Quantity.covariance; dates are exact and their order is retained.
        """
        scalar = isinstance(epochs, datetime)
        dates = (epochs,) if scalar else _ordered(epochs)
        if not dates or any(
            not isinstance(t, datetime) or t.tzinfo is not None or t.fold for t in dates
        ):
            raise ValueError("Require explicit naive civil prediction epochs")
        days = np.array([(t - self.reference).total_seconds() / 86400 for t in dates])
        angle = 2 * np.pi * (np.remainder(days, _DAYS_PER_YEAR) / _DAYS_PER_YEAR)
        design = np.column_stack(
            (np.ones_like(days), days / _DAYS_PER_YEAR, np.sin(angle), np.cos(angle))
        )
        values = np.array(
            [
                p.nominal.m_as(unit)
                for p, unit in zip(self.parameters, self.parameter_units, strict=True)
            ]
        )
        nominal = design @ values * self.intercept.original_unit
        if scalar:
            nominal = nominal[0]
        return propagate(
            nominal, *((p, design[:, i : i + 1]) for i, p in enumerate(self.parameters))
        )
