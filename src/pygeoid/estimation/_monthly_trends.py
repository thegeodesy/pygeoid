"""Sitewise dated trend adjustment without a dense covariance."""

from collections.abc import Mapping
from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.analysis import RankError
from thegeodesy.metrology import magnitude_in

from ._annual_trend import _dated_trend, _InsufficientSupport


def _monthly_trends(
    rows, *, months, epochs, windows, reference, max_sites, source_responses=None
):
    """Each row is (site ID, observations, weights, valid mask).

    Optional source_responses maps every site to named full-month signed
    observation responses. Successful dated results then append a mode
    response record; the default result layout and failed sites are unchanged.
    """
    if source_responses is not None and not isinstance(source_responses, Mapping):
        raise ValueError("Expected responses by site")
    if type(max_sites) is not int or max_sites < 1:
        raise ValueError("Invalid site budget")
    months, epochs, windows = tuple(months), tuple(epochs), tuple(windows)
    seen = set()
    for i, (key, obs, weights, valid) in enumerate(rows):
        if (
            i >= max_sites
            or key in seen
            or key is None
            or (isinstance(key, str) and not key.strip())
        ):
            raise ValueError("Duplicate site or site budget exceeded")
        seen.add(key)
        if source_responses is not None and key not in source_responses:
            raise ValueError("Missing site response declarations")
        try:
            result = _dated_trend(
                months,
                epochs,
                obs,
                reference=reference,
                weights=weights,
                valid=valid,
                windows=windows,
            )
        except _InsufficientSupport:
            yield key, None, "insufficient support"
        except RankError:
            yield key, None, "rank deficient"
        else:
            if source_responses is not None:
                response = _trend_responses(result, obs, source_responses[key])
                result = (*result, response)
            yield key, result, None
    if source_responses is not None and set(source_responses) != seen:
        raise ValueError("Unknown site response declarations")


class _TrendResponses(NamedTuple):
    sources: tuple
    reference: object
    rate: u.Quantity
    amplitude: u.Quantity
    phase: u.Quantity | None
    responses: dict
    covariance: dict


def _trend_responses(dated, observations, modes):
    """Propagate signed source-standard responses with the existing fit gain.

    Each source is an independent unit-variance direction already scaled
    by its uncertainty. A repeated label across sites identifies a shared
    direction, and no extra diagonal or cross-site covariance is inferred.
    Covariance entries are keyed by output pairs and have product units.
    """
    _, _, _, reference, (fit, unit, valid, formal_phase) = dated
    if not isinstance(modes, Mapping) or any(
        not isinstance(key, str) or not key.strip() for key in modes
    ):
        raise ValueError("Expected named source responses")
    sources = tuple(modes)
    columns = []
    for value in modes.values():
        raw = magnitude_in(value, unit)
        x = np.asarray(raw)
        if (
            np.ma.is_masked(raw)
            or x.dtype.kind not in "fiu"
            or x.shape != valid.shape
            or not np.isfinite(x[valid]).all()
        ):
            raise ValueError("Invalid source response support")
        columns.append(x[valid])
    matrix = np.column_stack(columns) if columns else np.empty((int(valid.sum()), 0))
    with np.errstate(over="ignore", invalid="ignore"):
        parameter = fit.gain @ matrix
    if not np.isfinite(parameter).all():
        raise ValueError("Unrepresentable parameter response")

    sine, cosine = fit.parameters[2:]
    amp = np.hypot(sine, cosine)
    # Use the same round-off margin as the existing annual fit. Amplitude
    # has no linear derivative at zero; its nominal value remains available.
    y = observations.magnitude[valid]
    resolution = (
        8 * np.finfo(float).eps * np.linalg.norm(np.abs(fit.gain[2:]) @ np.abs(y))
    )
    response = {"rate": parameter[1] * unit / u.year, "amplitude": None, "phase": None}
    phase = None
    if amp > resolution:
        a, b = sine / amp, cosine / amp
        response["amplitude"] = (a * parameter[2] + b * parameter[3]) * unit
        # As with the formal fit, omit a direction not resolved by its
        # largest directional standard uncertainty, now also from modes.
        limit = np.linalg.norm(parameter[2:], ord=2) if sources else 0
        if formal_phase is not None and amp > limit:
            phase = formal_phase
            response["phase"] = ((-b * parameter[2] + a * parameter[3]) / amp) * u.rad
    covariance = {}
    for k, x in response.items():
        for j, z in response.items():
            if x is not None and z is not None:
                with np.errstate(over="ignore", invalid="ignore"):
                    c = x.magnitude @ z.magnitude
                if not np.isfinite(c):
                    raise ValueError("Unrepresentable transformed covariance")
                covariance[k, j] = c * x.units * z.units
    return _TrendResponses(
        sources,
        reference,
        fit.parameters[1] * unit / u.year,
        amp * unit,
        phase,
        response,
        covariance,
    )
