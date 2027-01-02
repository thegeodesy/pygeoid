"""Contrasts of dated annual fits with shared observation responses."""

from collections.abc import Mapping, Set
from datetime import datetime, timedelta
from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in

_FIELDS = ("rate", "annual_sine", "annual_cosine")
_CONVENTION = "civil-365.25-day-sine-cosine"


class _TrendContrast(NamedTuple):
    ids: tuple
    reference: datetime
    period: u.Quantity
    convention: str
    support: tuple
    sources: tuple
    changes: dict
    responses: dict
    covariance: dict


def _civil(value):
    if not isinstance(value, datetime) or value.tzinfo is not None or value.fold:
        raise ValueError("Expected an unambiguous naive civil epoch")


def _fit_response(dated, modes, reference, unit, sources):
    if dated is None or len(dated) != 5:
        raise ValueError("Expected an estimable dated annual fit")
    months, epochs, windows, origin, (fit, fit_unit, valid, _) = dated
    _civil(origin)
    if (
        fit.rank != 4
        or valid.shape != (len(months),)
        or valid.dtype != bool
        or len(epochs) != len(months)
        or len(windows) != len(months)
        or fit.gain.shape != (4, int(valid.sum()))
        or fit.parameters.shape != (4,)
        or not np.isfinite(fit.gain).all()
        or not np.isfinite(fit.parameters).all()
    ):
        raise ValueError("Expected a full-rank fit on declared support")

    # The rate is per 365.25 days; phase is sin/cos of elapsed time.
    period = timedelta(days=365.25)
    offset = (reference - origin) % period
    if offset > period / 2:
        offset -= period
    angle = 2 * np.pi * (offset / period)
    c, s = np.cos(angle), np.sin(angle)
    transform = np.array([[0, 1, 0, 0], [0, 0, c, -s], [0, 0, s, c]])
    values = (fit.parameters * fit_unit).m_as(unit)
    matrix = np.zeros((valid.sum(), len(sources)))
    for i, source in enumerate(sources):
        if source not in modes:
            continue
        if not isinstance(modes[source], u.Quantity):
            raise TypeError("Explicit observation response units required")
        raw = magnitude_in(modes[source], unit)
        x = np.asarray(raw)
        if (
            np.ma.is_masked(raw)
            or x.dtype.kind not in "fiu"
            or x.shape != valid.shape
            or not np.isfinite(x[valid]).all()
        ):
            raise ValueError("Invalid source response support")
        matrix[:, i] = x[valid]
    # Each gain's numeric observations are expressed in the same common
    # unit. A constant conversion factor commutes with the linear fit.
    with np.errstate(over="ignore", invalid="ignore"):
        nominal = transform @ values
        response = (transform @ fit.gain) @ matrix
    if not np.isfinite(nominal).all() or not np.isfinite(response).all():
        raise ValueError("Unrepresentable transformed fit")
    return (
        nominal,
        response,
        tuple(
            (m, t, w)
            for m, t, w, keep in zip(months, epochs, windows, valid, strict=True)
            if keep
        ),
    )


def _trend_contrasts(
    left,
    right,
    *,
    ids,
    left_modes,
    right_modes,
    reference,
    periods,
    conventions,
):
    """Return labelled left-minus-right rate and harmonic changes.

    Parameters
    ----------
    left, right : tuple
        Successful five-item results of the existing dated annual fit
        (_dated_trend). The fits may cover different months or windows.
        Missing or rank-deficient fits are not estimable.
    ids : pair of str
        Ordered labels for the two fits.
    left_modes, right_modes : mapping
        Source labels to signed, unitful, full-month observation responses
        scaled to independent unit-standard directions. The same label
        identifies the same direction in both fits. Include responses of
        reference subtraction, even for reference observations outside
        either fit's retained months. An absent label explicitly means
        zero response; unknown active responses are rejected.
    reference : datetime
        Common naive civil phase origin.
    periods : pair of pint.Quantity
        Explicit periods; both must be 365.25 days, as in the dated fit.
    conventions : pair of str
        Both must declare 'civil-365.25-day-sine-cosine'. The fit is in
        sine, cosine order with positive elapsed time.

    Returns
    -------
    _TrendContrast
        Source labels, retained support per fit, common epoch and labelled
        rate (observation unit/year), sine and cosine (observation unit)
        contrasts, with signed response vectors and covariance entries
        in corresponding product units. Uses the left observation unit.
        No independent formal fit covariance is added to declared modes.

    Notes
    -----
    Rotate harmonic pairs into the common origin before differencing;
    rate is invariant under this shift. Use the existing adjustment gain
    for the signed modes; a common source is subtracted before forming
    the covariance. No phase is inferred at zero amplitude. Same month
    labels alone do not establish shared observations or independence.
    """
    if any(
        isinstance(x, (str, bytes, Mapping, Set)) for x in (ids, periods, conventions)
    ):
        raise ValueError("Expected ordered pairs of fit metadata")
    ids = tuple(ids)
    if len(ids) != 2 or any(not isinstance(k, str) or not k.strip() for k in ids):
        raise ValueError("Expected two fit labels")
    _civil(reference)
    periods = tuple(periods)
    if len(periods) != 2 or any(
        not isinstance(p, u.Quantity)
        or p.ndim
        or np.ma.is_masked(p.magnitude)
        or np.asarray(p.magnitude).dtype.kind not in "fiu"
        or p.m_as(u.day) != 365.25
        for p in periods
    ):
        raise ValueError("Both fitted periods must equal 365.25 days")
    if tuple(conventions) != (_CONVENTION, _CONVENTION):
        raise ValueError("Incompatible fitted conventions")
    for modes in (left_modes, right_modes):
        if not isinstance(modes, Mapping) or any(
            not isinstance(k, str) or not k.strip() for k in modes
        ):
            raise ValueError("Expected named source responses")
    if left is None or right is None or len(left) != 5 or len(right) != 5:
        raise ValueError("Expected an estimable dated annual fit")
    unit = left[-1][1]
    sources = tuple(dict.fromkeys((*left_modes, *right_modes)))
    lv, L, ls = _fit_response(left, left_modes, reference, unit, sources)
    rv, R, rs = _fit_response(right, right_modes, reference, unit, sources)
    with np.errstate(over="ignore", invalid="ignore"):
        value, response = lv - rv, L - R
        covariance = response @ response.T
    if not all(np.isfinite(a).all() for a in (value, response, covariance)) or np.any(
        (covariance.diagonal() == 0) & np.any(response != 0, axis=1)
    ):
        raise ValueError("Unrepresentable contrast")
    units = (unit / u.year, unit, unit)
    return _TrendContrast(
        ids,
        reference,
        periods[0],
        _CONVENTION,
        (ls, rs),
        sources,
        {k: value[i] * units[i] for i, k in enumerate(_FIELDS)},
        {k: response[i] * units[i] for i, k in enumerate(_FIELDS)},
        {
            (k, j): covariance[i, h] * units[i] * units[h]
            for i, k in enumerate(_FIELDS)
            for h, j in enumerate(_FIELDS)
        },
    )
