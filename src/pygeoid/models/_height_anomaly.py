"""Linear Bruns height anomaly for explicitly matched potentials."""

from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in


class _HeightAnomaly(NamedTuple):
    disturbing: u.Quantity
    datum: u.Quantity
    total: u.Quantity


def _height_anomaly(T, gamma, *, datum=None):
    """Return T/gamma and optional (U0-W0)/gamma, all in metres."""
    potential = u.m**2 / u.s**2
    g = u.m / u.s**2
    if datum is None:
        datum = 0 * potential
    values = [
        magnitude_in(q, unit)
        for q, unit in ((T, potential), (gamma, g), (datum, potential))
    ]
    if any(
        np.ma.is_masked(x)
        or np.asarray(x).dtype.kind not in "fiu"
        or not np.isfinite(x).all()
        for x in values
    ):
        raise ValueError("Invalid same-site quantities")
    if len({np.shape(x) for x in values if np.ndim(x)}) > 1 or any(
        not np.size(x) for x in values
    ):
        raise ValueError("Expected paired sites or scalars")
    t, g, d = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in values))
    if np.any(g <= 0):
        raise ValueError("Normal gravity must be positive")
    with np.errstate(over="raise", invalid="raise"):
        a, b, c = t / g, d / g, (t + d) / g
    return _HeightAnomaly(a * u.m, b * u.m, c * u.m)


class _Telluroid(NamedTuple):
    height_q: u.Quantity
    height_anomaly: u.Quantity
    residual: u.Quantity


def _scalar_magnitude(value, unit):
    raw = magnitude_in(value, unit)
    if (
        np.ma.is_masked(raw)
        or np.asarray(raw).dtype.kind not in "fiu"
        or np.ndim(raw)
        or not np.isfinite(raw)
    ):
        raise ValueError("Expected a finite real scalar quantity")
    value = float(raw)
    if not np.isfinite(value):
        raise ValueError("Quantity exceeds binary64 range")
    return value


def _locate_telluroid(
    normal_potential, height_p, total_potential, *, bracket, height_tol, potential_tol
):
    """Locate Q on P's geodetic normal by solving U(Q) = W(P).

    The caller supplies a continuous, strictly decreasing normal potential
    callable accepting ellipsoidal heights as scalar length quantities and
    returning scalar potential quantities. P and Q use the same ellipsoid,
    body, frame, epoch and potential datum. Supply total potential at P
    (including the centrifugal term where applicable), not disturbing
    potential, and an ordered closed height bracket on which U decreases.

    Both tolerances are positive, explicit scalar quantities (length and
    potential respectively). The returned residual is U(Q)-W(P); the
    signed height anomaly is h(P)-h(Q), not the linear T/gamma result of
    _height_anomaly. A bracket endpoint equal to W(P) is permitted.

    Bisection checks strict monotonicity of sampled heights and bracket
    closure. It cannot prove continuity or monotonicity between samples;
    establishing a physically admissible support is the caller's task.
    Both the remaining bracket width and the absolute potential residual
    must meet the tolerances unless equality is attained at a sample.
    """
    potential = u.m**2 / u.s**2
    hp = _scalar_magnitude(height_p, u.m)
    wp = _scalar_magnitude(total_potential, potential)
    dx = _scalar_magnitude(height_tol, u.m)
    du = _scalar_magnitude(potential_tol, potential)
    lo, hi = (_scalar_magnitude(h, u.m) for h in bracket)
    if dx <= 0 or du <= 0 or not lo < hi or not np.isfinite(hi - lo):
        raise ValueError("Expected positive tolerances and a finite ordered bracket")

    def sample(height):
        return _scalar_magnitude(normal_potential(height * u.m), potential)

    def result(height, value):
        difference, residual = hp - height, value - wp
        if not np.isfinite(difference) or not np.isfinite(residual):
            raise ValueError("Nonfinite telluroid difference or residual")
        if abs(residual) > du:
            raise ValueError("Telluroid potential tolerance not met")
        return _Telluroid(height * u.m, difference * u.m, residual * potential)

    ulo, uhi = sample(lo), sample(hi)
    if not ulo > uhi:
        raise ValueError("Ambiguous or non-decreasing normal potential support")
    if not uhi <= wp <= ulo:
        raise ValueError("Total potential is outside normal potential bracket")

    # Always sample the interior even for a root at an endpoint, so
    # an immediately observable plateau or reversal is not accepted.
    for _ in range(2048):
        mid = lo + (hi - lo) / 2
        if lo < mid < hi:
            umid = sample(mid)
            if not uhi < umid < ulo:
                raise ValueError("Ambiguous normal potential support")
            if umid == wp:
                return result(mid, umid)
        elif hi - lo > dx:
            raise ValueError("Telluroid height tolerance is not attainable")

        if ulo == wp:
            return result(lo, ulo)
        if uhi == wp:
            return result(hi, uhi)

        if hi - lo <= dx:
            height, value = min(
                ((lo, ulo), (hi, uhi)), key=lambda pair: abs(pair[1] - wp)
            )
            if abs(value - wp) <= du:
                return result(height, value)
        if not lo < mid < hi:
            raise ValueError("Telluroid potential tolerance is not attainable")
        if umid > wp:
            lo, ulo = mid, umid
        else:
            hi, uhi = mid, umid
    raise ValueError("Telluroid bisection did not converge")
