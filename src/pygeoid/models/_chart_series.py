"""Chart-ready values without applying a service display convention."""

from dataclasses import replace

import numpy as np
from thegeodesy.numerics import Harmonics, harmonic_index

from ._degree_amplitude import _physical_amplitude
from ._degree_power import _degree_power


def _chart_series(model, normal_zonals, *, degrees, radius, excluded):
    """Normal zonals must be supplied in the model's own expansion reference."""
    selected = tuple(degrees)
    omit = tuple(excluded)
    if (
        len(set(selected)) != len(selected)
        or not selected
        or any(
            type(n) is not int or not model.first_degree <= n <= model.degree
            for n in selected
        )
        or any(type(n) is not int for n in omit)
        or len(set(omit)) != len(omit)
        or set(omit) - set(selected)
    ):
        raise ValueError("Invalid display degree set")
    c = model.coefficients.cosine.copy()
    for n, v in normal_zonals.items():
        if (
            type(n) is not int
            or n < model.first_degree
            or n > model.degree
            or np.ma.is_masked(v)
            or hasattr(v, "units")
            or np.ndim(v)
            or np.asarray(v).dtype.kind not in "fiu"
            or not np.isfinite(v)
        ):
            raise ValueError("Invalid normal zonal")
        c[harmonic_index(n, 0)] -= v
    residual = replace(model, coefficients=Harmonics(c, model.coefficients.sine))
    raw = _degree_power(model)
    diff = _degree_power(residual)
    _, p, g, _, _ = _physical_amplitude(residual, radius, diff.degree, diff.amplitude)
    i = np.array(selected) - model.first_degree
    return (
        selected,
        raw.power[i],
        c[[harmonic_index(n, 0) for n in selected]],
        diff.power[i],
        p[i],
        g[i],
        tuple(n in omit for n in selected),
    )
