"""Matched, explicitly identified spherical degree potential layers."""

import numpy as np
from thegeodesy.metrology import magnitude_in, u

from ._compensation_layers import _radial_scale
from ._complete_anomaly import _isostatic_response


def _layer_anomaly(global_field, layers, *, degrees, radius, body):
    """Each field is (identity, body, evaluation radius, degrees, potential)."""
    identity, gb, gr, gn, g = global_field
    ref = magnitude_in(gr, u.m)
    if (
        identity is None
        or (isinstance(identity, (float, np.floating)) and not np.isfinite(identity))
        or (isinstance(identity, str) and not identity.strip())
        or gb != body
        or np.ma.is_masked(ref)
        or not np.array_equal(ref, magnitude_in(radius, u.m))
        or np.ma.is_masked(gn)
        or not np.array_equal(gn, degrees)
    ):
        raise ValueError("Inconsistent global field reference")
    checked = []
    for k, b, r, n, v in layers:
        if k == identity or np.ma.is_masked(n) or not np.array_equal(n, degrees):
            raise ValueError("Duplicate field or incompatible degree labels")
        checked.append((k, b, r, v))
    return _isostatic_response(g, checked, degrees=degrees, radius=radius, body=body)


def _paired_layer_anomaly(global_field, layers, *, degrees, radius, body):
    """Continue labelled exterior degree potentials to one common surface.

    Fields have the same tuple layout as _layer_anomaly, but their radii
    identify where the supplied potentials were evaluated. Each reference
    radius may be scalar or have the common site shape. Only outward
    continuation along the same directions is supported.
    """
    if hasattr(degrees, "units") or np.ma.is_masked(degrees):
        raise ValueError("Expected explicit degree indices")
    n = np.asarray(degrees)
    if (
        n.ndim != 1
        or not n.size
        or n.dtype.kind not in "iu"
        or np.any(n < 0)
        or len(set(n)) != len(n)
    ):
        raise ValueError("Invalid degree indices")

    def real(quantity, unit):
        raw = magnitude_in(quantity, unit)
        a = np.asarray(raw)
        if (
            np.ma.is_masked(raw)
            or a.dtype.kind not in "fiu"
            or not np.isfinite(a).all()
        ):
            raise ValueError("Expected finite real quantities")
        return a.astype(float)

    r = real(radius, u.m)
    if np.any(r <= 0):
        raise ValueError("Expected positive evaluation radius")
    unit = u.m**2 / u.s**2

    def continue_field(field):
        identity, layer_body, ref, labels, potential = field
        if (
            np.ma.is_masked(labels)
            or hasattr(labels, "units")
            or np.asarray(labels).dtype.kind not in "iu"
            or not np.array_equal(labels, n)
        ):
            raise ValueError("Incompatible degree labels")
        a = real(ref, u.m)
        v = real(potential, unit)
        if (
            a.shape not in ((), r.shape)
            or v.shape != (*r.shape, n.size)
            or np.any(a <= 0)
            or np.any(a > r)
        ):
            raise ValueError("Expected matched exterior evaluation support")
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            powers = n.astype(float) + 1
            radial = (a / r)[..., None] ** powers
            dm, de = _radial_scale(radial, a, r, powers)
            vm, ve = np.frexp(v)
            values = np.ldexp(vm * dm, ve + de)
        if not np.isfinite(values).all() or np.any((v != 0) & (values == 0)):
            raise ValueError("Unrepresentable continued potential")
        return identity, layer_body, radius, n, values * unit

    return _layer_anomaly(
        continue_field(global_field),
        [continue_field(layer) for layer in layers],
        degrees=n,
        radius=radius,
        body=body,
    )
