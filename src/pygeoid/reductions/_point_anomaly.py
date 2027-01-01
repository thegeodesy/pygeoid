"""Exact gravity magnitude comparisons at explicitly matched P and Q."""

from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in


def _point_anomaly(actual, normal_p, normal_q, *, ids):
    """Each input is (ordered evaluation IDs, acceleration vectors)."""
    ids = tuple(ids)
    arrays = []
    for labels, quantity in (actual, normal_p, normal_q):
        v = magnitude_in(quantity, u.m / u.s**2)
        if (
            tuple(labels) != ids
            or np.ma.is_masked(v)
            or np.asarray(v).dtype.kind not in "fiu"
            or np.shape(v) != (len(ids), 3)
            or not np.isfinite(v).all()
        ):
            raise ValueError("Invalid matched vector support")
        arrays.append(np.asarray(v, dtype=float))
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Duplicate site identity")
    a, p, q = arrays
    norms = [np.hypot(np.hypot(v[:, 0], v[:, 1]), v[:, 2]) for v in arrays]
    g, gp, gq = norms
    if np.any(gp <= 0) or np.any(gq <= 0):
        raise ValueError("Undefined normal direction")
    unit = u.m / u.s**2
    return (
        ids,
        (g - gp) * unit,
        (g - gq) * unit,
        np.sum((a - p) * (p / gp[:, None]), axis=1) * unit,
        np.sum((a - q) * (q / gq[:, None]), axis=1) * unit,
    )


class _PointAnomalyComparison(NamedTuple):
    ids: tuple
    disturbance: u.Quantity
    q_ids: tuple
    anomaly: u.Quantity | None
    spherical_disturbance: u.Quantity
    spherical_anomaly: u.Quantity


def _compare_point_anomalies(
    actual, normal_p, normal_q, *, ids, potential, radial_derivative, radius
):
    """Compare exact magnitudes and named spherical approximations at P.

    All inputs are (ordered site IDs, quantity). The normal vector at Q
    may be absent (None) or available only at a subset of P. Q labels are
    P site IDs, not Q coordinates. The caller supplies the matched geometry,
    including the chosen height anomaly, reference potential and convention.
    The radial derivative is positive outwards; the gravity results use
    positive-down scalar differences in m/s².
    """
    ids = tuple(ids)
    _, disturbance, _, _, _ = _point_anomaly(actual, normal_p, normal_p, ids=ids)
    unit = u.m / u.s**2

    scalars = []
    for (labels, quantity), expected_unit in (
        (potential, u.m**2 / u.s**2),
        (radial_derivative, unit),
        (radius, u.m),
    ):
        raw = magnitude_in(quantity, expected_unit)
        value = np.asarray(raw)
        if (
            tuple(labels) != ids
            or np.ma.is_masked(raw)
            or value.dtype.kind not in "fiu"
            or value.shape != (len(ids),)
            or not np.isfinite(value).all()
        ):
            raise ValueError("Invalid matched scalar support")
        scalars.append(value.astype(float))
    t, dr, r = scalars
    if np.any(r <= 0):
        raise ValueError("Expected positive radius")
    with np.errstate(over="ignore", invalid="ignore"):
        spherical = -dr - 2 * (t / r)
    if not np.isfinite(spherical).all() or not np.isfinite(disturbance.magnitude).all():
        raise ValueError("Unrepresentable gravity result")

    q_ids, anomaly = (), None
    if normal_q is not None:
        q_ids = tuple(normal_q[0])
        if len(set(q_ids)) != len(q_ids) or not set(q_ids) <= set(ids):
            raise ValueError("Invalid Q support")
        if not q_ids:
            raise ValueError("Use None for absent Q support")
        positions = {key: i for i, key in enumerate(ids)}
        index = [positions[key] for key in q_ids]
        _, _, anomaly, _, _ = _point_anomaly(
            (q_ids, actual[1][index]),
            (q_ids, normal_p[1][index]),
            (q_ids, normal_q[1]),
            ids=q_ids,
        )
        if not np.isfinite(anomaly.magnitude).all():
            raise ValueError("Unrepresentable gravity result")
    return _PointAnomalyComparison(
        ids, disturbance, q_ids, anomaly, -dr * unit, spherical * unit
    )
