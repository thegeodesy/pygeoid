"""Chart-ready values without applying a service display convention."""

from dataclasses import replace
from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.numerics import Harmonics, harmonic_index

from ._degree_amplitude import _physical_amplitude
from ._degree_power import _degree_power
from ._paired_power import _paired_power


def _chart_selection(model, degrees, excluded):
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
    return selected, omit


def _chart_series(model, normal_zonals, *, degrees, radius, excluded):
    """Normal zonals must be supplied in the model's own expansion reference.

    A missing evaluation radius leaves the physical amplitudes unresolved.
    """
    selected, omit = _chart_selection(model, degrees, excluded)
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
    p = g = None
    if radius is not None:
        _, p, g, _, _ = _physical_amplitude(
            residual, radius, diff.degree, diff.amplitude
        )
    i = np.array(selected) - model.first_degree
    return (
        selected,
        raw.power[i],
        c[[harmonic_index(n, 0) for n in selected]],
        diff.power[i],
        None if p is None else p[i],
        None if g is None else g[i],
        tuple(n in omit for n in selected),
    )


class _ChartPair(NamedTuple):
    degree: np.ndarray
    left_potential: u.Quantity
    right_potential: u.Quantity
    left_radial: u.Quantity
    right_radial: u.Quantity
    potential_residual: u.Quantity
    radial_residual: u.Quantity
    zonal_residual: np.ndarray
    difference_power: np.ndarray
    selected: np.ndarray
    displayed: np.ndarray


def _chart_pair(left, right, normal_zonals, *, degrees, radius, excluded, complete):
    """Compare normal-field residual RMS curves on an already aligned band.

    Signed residuals are left minus right (RMS differences, not the RMS
    of the coefficient difference). The signed zonal difference and
    coefficient difference power are also retained. Selection and display
    are inclusion masks on the full band; neither alters any curve value.
    """
    a, _, _, difference, _ = _paired_power(left, right, complete=complete)
    selected, excluded = _chart_selection(left, degrees, excluded)
    kwargs = dict(degrees=tuple(map(int, a.degree)), radius=radius, excluded=())
    _, _, _, _, ap, ag, _ = _chart_series(left, normal_zonals, **kwargs)
    _, _, _, _, bp, bg, _ = _chart_series(right, normal_zonals, **kwargs)
    selected_mask = np.isin(a.degree, selected)
    return _ChartPair(
        a.degree,
        ap,
        bp,
        ag,
        bg,
        ap - bp,
        ag - bg,
        left.coefficients.cosine[[harmonic_index(int(n), 0) for n in a.degree]]
        - right.coefficients.cosine[[harmonic_index(int(n), 0) for n in a.degree]],
        difference,
        selected_mask,
        selected_mask & ~np.isin(a.degree, excluded),
    )
