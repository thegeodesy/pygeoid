"""Combine already supplied degree potentials for complete spherical anomalies."""

from itertools import chain
from math import fsum

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in


def _complete_anomaly(global_potential, topographic_potential, *, degrees, radius):
    """Return global anomaly, inward topographic attraction, and difference.

    The last axis contains common-reference degree potentials at the
    specified evaluation radii, in m²/s². Uz and Ince (2026), doi:10.1093/gji/ggaf473,
    eqs 3–6, give the inward-positive result in m/s². To obtain it,
    apply n-1 to global terms and n+1 to topographic terms, divide by r.
    """
    if hasattr(degrees, "units") or np.ma.is_masked(degrees):
        raise ValueError("Expected unmasked degree indices")
    for value in (global_potential, topographic_potential, radius):
        if isinstance(value, u.Quantity) and (
            np.ma.is_masked(value.magnitude)
            or np.asarray(value.magnitude).dtype.kind not in "fiu"
        ):
            raise ValueError("Expected unmasked real potentials and radii")
    n = np.asarray(degrees)
    a = np.asarray(magnitude_in(global_potential, u.m**2 / u.s**2))
    b = np.asarray(magnitude_in(topographic_potential, u.m**2 / u.s**2))
    r = np.asarray(magnitude_in(radius, u.m))
    if (
        n.ndim != 1
        or not n.size
        or n.dtype.kind not in "iu"
        or np.any(n < 0)
        or len(set(n)) != len(n)
        or a.shape != b.shape
        or a.shape[-1:] != n.shape
        or r.shape != a.shape[:-1]
    ):
        raise ValueError("Incompatible degree and radius support")
    if not all(np.isfinite(v).all() for v in (a, b, r)) or np.any(r <= 0):
        raise ValueError("Expected finite terms and positive radii")
    with np.errstate(over="raise", invalid="raise"):
        # Retain a small residual even if it is lost in either rounded subtotal.
        def total(terms):
            rows = terms.reshape(-1, n.size)
            return np.fromiter(map(fsum, rows), float).reshape(r.shape) / r

        g = a * (n.astype(float) - 1)
        t = b * (n.astype(float) + 1)
        unit = u.m / u.s**2
        rows = (
            chain(x, -y)
            for x, y in zip(g.reshape(-1, n.size), t.reshape(-1, n.size), strict=True)
        )
        residual = np.fromiter(map(fsum, rows), float).reshape(r.shape) / r
        return total(g) * unit, total(t) * unit, residual * unit


def _isostatic_response(global_potential, layers, *, degrees, radius, body):
    """Combine explicitly co-located degree potentials and retain layer IDs.

    Each layer is (identity, body, evaluation radius, degree potentials).
    """
    if not isinstance(body, str) or not body.strip():
        raise ValueError("Explicit body required")
    ids = []
    terms = []
    unit = u.m**2 / u.s**2
    for identity, layer_body, layer_radius, potential in layers:
        if (
            identity in ids
            or identity is None
            or (isinstance(identity, str) and not identity.strip())
            or (
                isinstance(identity, (float, np.floating)) and not np.isfinite(identity)
            )
        ):
            raise ValueError("Duplicate or missing layer identity")
        r = magnitude_in(layer_radius, u.m)
        if (
            layer_body != body
            or np.ma.is_masked(r)
            or np.asarray(r).dtype.kind not in "fiu"
            or not np.array_equal(r, magnitude_in(radius, u.m))
        ):
            raise ValueError("Incompatible layer surface")
        if potential.shape != global_potential.shape:
            raise ValueError("Incompatible layer degree support")
        ids.append(identity)
        raw = magnitude_in(potential, unit)
        if (
            np.ma.is_masked(raw)
            or np.asarray(raw).dtype.kind not in "fiu"
            or not np.isfinite(raw).all()
        ):
            raise ValueError("Expected finite real layer potentials")
        terms.append(np.asarray(raw, dtype=float))
    # A small residual may precede two much larger opposite contributions.
    if len(terms) > 2:
        rows = zip(*(v.flat for v in terms), strict=True)
        total = np.fromiter(map(fsum, rows), float).reshape(global_potential.shape)
    else:
        total = sum(terms, np.zeros(global_potential.shape))
    return tuple(ids), _complete_anomaly(
        global_potential, total * unit, degrees=degrees, radius=radius
    )
