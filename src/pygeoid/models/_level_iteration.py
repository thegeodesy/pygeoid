"""Solve independently bracketed, labelled total-potential levels."""

from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in

from ._gravity import _ids
from ._height_anomaly import _scalar_magnitude

_POT = u.m**2 / u.s**2
_GRAD = u.m / u.s**2


class _LevelSolutions(NamedTuple):
    ids: tuple[str, ...]
    height: u.Quantity
    residual: u.Quantity
    sampled_height: u.Quantity
    iterations: np.ndarray
    mask: np.ndarray
    status: tuple[str, ...]


def _column(values, unit, size):
    raw = magnitude_in(values, unit)
    if (
        np.ma.is_masked(raw)
        or np.asarray(raw).dtype.kind not in "fiu"
        or np.shape(raw) != (size,)
    ):
        raise ValueError("Expected one real quantity per site")
    return np.asarray(raw, dtype=float).copy()


def _level_iteration(
    ids,
    potential,
    derivative,
    *,
    datum,
    lower,
    upper,
    height_tol,
    potential_tol,
    max_iterations=100,
):
    """Solve W(h)=W0 separately on each labelled geodetic normal.

    Heights are ellipsoidal lengths, positive outward; the potential W
    (gravitation plus centrifugal potential where applicable) is positive
    in the ICGEM 2023 convention. The signed derivative is dW/dh (m/s²),
    NOT downward gravity magnitude or a derivative along a different axis.
    Both callbacks accept (ordered IDs, heights in metres) and return
    (same IDs, quantity vector, boolean missing vector). The caller binds
    the fixed horizontal coordinates, body, ellipsoid, frame, epoch, tide
    system and datum consistently and establishes continuous decreasing
    support. Sampling cannot establish continuity between evaluations.

    Datum is a scalar potential; lower and upper are per-site vectors of
    lengths. Both tolerances must be positive scalars. Bisection checks
    finite decreasing sampled potential and strictly negative derivative.
    Convergence needs both bracket width and absolute residual tolerances,
    except for an exactly attained root. Endpoints are checked, including
    an interior sample when representable, before returning an exact root.
    Iterations count interior evaluations, not initial endpoint samples.
    Failed sites have masked NaN heights; residual and sampled_height
    describe the last finite, accepted sample, not a failed site's root.
    Explicit missingness, invalid support and iteration exhaustion are
    per-site failures. Structural callback errors and incompatible units
    raise rather than being mistaken for missing data.

    >>> ids = ("A",)
    >>> def w(ids, h):
    ...     return ids, (10 - h.m_as(u.m)) * _POT, [False]
    >>> def dw(ids, h):
    ...     return ids, [-1] * _GRAD, [False]
    >>> ans = _level_iteration(ids, w, dw, datum=5*_POT,
    ...     lower=[0]*u.m, upper=[10]*u.m, height_tol=1e-5*u.m,
    ...     potential_tol=1e-5*_POT)
    >>> ans.height.m_as(u.m).tolist(), ans.iterations.tolist()
    ([5.0], [1])
    """
    ids = _ids(ids)
    n = len(ids)
    target = _scalar_magnitude(datum, _POT)
    dx = _scalar_magnitude(height_tol, u.m)
    dw = _scalar_magnitude(potential_tol, _POT)
    if (
        not callable(potential)
        or not callable(derivative)
        or dx <= 0
        or dw <= 0
        or type(max_iterations) is not int
        or max_iterations <= 0
    ):
        raise ValueError("Expected callbacks, positive tolerances and iteration limit")
    lo = _column(lower, u.m, n)
    hi = _column(upper, u.m, n)
    height = np.full(n, np.nan)
    residual = np.full(n, np.nan)
    sampled_height = np.full(n, np.nan)
    iterations = np.zeros(n, dtype=int)
    status = np.full(n, "pending", dtype=object)
    with np.errstate(over="ignore", invalid="ignore"):
        valid = np.isfinite(lo) & np.isfinite(hi) & np.isfinite(hi - lo) & (lo < hi)
    status[~valid] = "invalid_bracket"

    def sample(index, heights):
        labels = tuple(ids[i] for i in index)

        def evaluate(callback, unit):
            keys, values, missing = callback(labels, heights.copy() * u.m)
            if (
                _ids(keys) != labels
                or np.ma.is_masked(missing)
                or np.asarray(missing).dtype != bool
                or np.shape(missing) != (len(index),)
            ):
                raise ValueError("Mismatched callback sample support")
            return _column(values, unit, len(index)), np.asarray(missing).copy()

        w, wm = evaluate(potential, _POT)
        g, gm = evaluate(derivative, _GRAD)
        with np.errstate(over="ignore", invalid="ignore"):
            r = w - target
        missing = wm | gm
        acceptable = np.isfinite(r) & np.isfinite(g) & (g < 0)
        status[index[missing]] = "missing"
        status[index[~missing & ~acceptable]] = "invalid_sample"
        good = ~missing & acceptable
        residual[index[good]] = r[good]
        sampled_height[index[good]] = heights[good]
        return r

    def pending():
        return np.flatnonzero(status == "pending")

    left = np.full(n, np.nan)
    right = np.full(n, np.nan)
    for bound, values in ((lo, left), (hi, right)):
        index = pending()
        if index.size:
            values[index] = sample(index, bound[index])
    index = pending()
    valid = (left[index] > right[index]) & (left[index] >= 0) & (right[index] <= 0)
    status[index[~valid]] = "unbracketed"

    def accept(i, h, r):
        height[i] = sampled_height[i] = h
        residual[i] = r
        status[i] = "converged"

    for _ in range(max_iterations):
        index = pending()
        if not index.size:
            break
        mid = lo[index] + (hi[index] - lo[index]) / 2
        interior = (lo[index] < mid) & (mid < hi[index])
        trial = index[interior]
        values = np.full(n, np.nan)
        if trial.size:
            iterations[trial] += 1
            values[trial] = sample(trial, mid[interior])
        for i, h, can_sample in zip(index, mid, interior, strict=True):
            if status[i] != "pending":
                continue
            r = values[i]
            if can_sample:
                if not right[i] < r < left[i]:
                    status[i] = "nonmonotone"
                    continue
                if r == 0:
                    accept(i, h, r)
                    continue
            if left[i] == 0:
                accept(i, lo[i], left[i])
                continue
            if right[i] == 0:
                accept(i, hi[i], right[i])
                continue
            if can_sample:
                if r > 0:
                    lo[i], left[i] = h, r
                else:
                    hi[i], right[i] = h, r
            best_h, best_r = min(
                ((lo[i], left[i]), (hi[i], right[i])), key=lambda pair: abs(pair[1])
            )
            if hi[i] - lo[i] <= dx and abs(best_r) <= dw:
                accept(i, best_h, best_r)
            elif not can_sample:
                status[i] = "resolution_limit"
    status[pending()] = "iteration_limit"
    return _LevelSolutions(
        ids,
        height * u.m,
        residual * _POT,
        sampled_height * u.m,
        iterations,
        status != "converged",
        tuple(status),
    )
