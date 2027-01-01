"""Match independent labelled geoid-height input samples."""

from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in

from ._geoid_height import _geoid_height
from ._gravity import _ids


def _geoid_samples(ids, columns, *, density, G):
    """Columns are (ordered IDs, values, missing mask) for T0, Ts, gamma, H."""
    ids = _ids(ids)
    if len(columns) != 4:
        raise ValueError("Invalid sample identities")
    data = []
    mask = np.zeros(len(ids), bool)
    for labels, value, missing in columns:
        if (
            _ids(labels) != ids
            or value.shape != (len(ids),)
            or np.ma.is_masked(missing)
            or np.asarray(missing).dtype != bool
            or np.shape(missing) != (len(ids),)
        ):
            raise ValueError("Mismatched sample support")
        mask |= missing
        data.append(value)
    valid = ~mask
    if density.shape:
        if density.shape != mask.shape:
            raise ValueError("Mismatched density support")
        density = density[valid]
    if G.shape:
        raise ValueError("Expected a scalar gravitational constant")
    values = _geoid_height(*(q[valid] for q in data), density, G)
    result = []
    for q in values:
        full = np.full(len(ids), np.nan)
        full[valid] = q.magnitude
        result.append(full * q.units)
    return ids, mask, tuple(result)


class _ShiftedGeoidSamples(NamedTuple):
    ids: tuple[str, ...]
    ellipsoid_potential: tuple
    shifted_potential: tuple
    gamma: tuple
    terrain: tuple
    density: u.Quantity
    first_mask: np.ndarray
    mask: np.ndarray
    first_approximation: u.Quantity
    topographic_correction: u.Quantity
    n70: u.Quantity
    n71: u.Quantity


def _shifted_geoid_samples(ids, evaluator, *, gamma, terrain, density, G):
    """Evaluate two spherical-shell geoid approximations, not an exact geoid.

    The evaluator accepts (ordered IDs, ellipsoidal heights) and returns
    (IDs, disturbing potential W-U, missing mask). The first call uses
    zero heights; the second uses only valid first-approximation heights
    T0/gamma, at the same horizontal sites. Gamma is normal gravity on
    the ellipsoid; terrain contains heights H above the geoid, not
    ellipsoidal heights. These two columns follow _geoid_samples format.
    A second-pass omission leaves first-pass results available.
    """
    ids = _ids(ids)
    if not callable(evaluator):
        raise TypeError("Expected disturbing-potential evaluator")
    unit = u.m**2 / u.s**2

    def sample(labels, heights):
        keys, values, missing = evaluator(labels, heights)
        if (
            _ids(keys) != labels
            or values.shape != (len(labels),)
            or np.ma.is_masked(missing)
            or np.asarray(missing).dtype != bool
            or np.shape(missing) != (len(labels),)
        ):
            raise ValueError("Mismatched evaluator sample support")
        # A block evaluator may reuse its output array on the next call.
        return labels, values.copy(), np.asarray(missing).copy()

    t0 = sample(ids, np.zeros(len(ids)) * u.m)
    _, first_mask, (first, correction, n70, _) = _geoid_samples(
        ids, (t0, t0, gamma, terrain), density=density, G=G
    )
    active = ~first_mask
    shifted = np.full(len(ids), np.nan)
    shifted_mask = np.ones(len(ids), bool)
    if active.any():
        labels = tuple(key for key, use in zip(ids, active, strict=True) if use)
        _, values, missing = sample(labels, first[active])
        raw = magnitude_in(values[~missing], unit)
        if (
            np.ma.is_masked(raw)
            or np.asarray(raw).dtype.kind not in "fiu"
            or not np.isfinite(raw).all()
        ):
            raise ValueError("Invalid shifted disturbing potential")
        target = np.flatnonzero(active)[~missing]
        shifted[target] = raw
        shifted_mask[target] = False
    ts = ids, shifted * unit, shifted_mask
    _, final_mask, (_, _, _, n71) = _geoid_samples(
        ids, (t0, ts, gamma, terrain), density=density, G=G
    )
    return _ShiftedGeoidSamples(
        ids,
        t0,
        ts,
        gamma,
        terrain,
        density,
        first_mask,
        final_mask,
        first,
        correction,
        n70,
        n71,
    )
