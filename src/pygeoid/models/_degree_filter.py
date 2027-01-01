"""Apply an explicitly labelled degree transfer to a retained model."""

from dataclasses import replace

import numpy as np
from thegeodesy.numerics import Harmonics, harmonic_index, harmonic_size

from ._model import GravityModel


def _degree_filter(model, degrees, factors, *, complete):
    """Return filtered coefficients and absolute marginal error scaling."""
    if (
        not isinstance(model, GravityModel)
        or complete is not True
        or (model.source and any("omitted" in x.lower() for x in model.source.notes))
    ):
        raise ValueError("Explicit complete support required")
    if hasattr(degrees, "units") or hasattr(factors, "units"):
        raise ValueError("Expected numerical degrees and transfer factors")
    n = np.asarray(degrees)
    f = np.asarray(factors)
    if (
        np.ma.is_masked(degrees)
        or np.ma.is_masked(factors)
        or n.dtype.kind not in "iu"
        or f.dtype.kind not in "fiu"
        or not np.array_equal(n, np.arange(int(model.first_degree), model.degree + 1))
        or f.shape != n.shape
        or not np.isfinite(f).all()
    ):
        raise ValueError("Invalid degree transfer")

    # Signed integer minima do not have a positive integer counterpart.
    if f.dtype.kind in "iu":
        f = f.astype(float)

    def scale(series, weights):
        channels = []
        for a in (series.cosine, series.sine):
            b = a.copy()
            for k, w in zip(n, weights, strict=True):
                lo, hi = harmonic_index(int(k), 0), harmonic_size(int(k))
                with np.errstate(over="ignore", under="ignore"):
                    b[lo:hi] *= w
                if not np.isfinite(b[lo:hi]).all() or np.any(
                    (a[lo:hi] != 0) & (w != 0) & (b[lo:hi] == 0)
                ):
                    raise ValueError("Unrepresentable filtered coefficient")
            channels.append(b)
        return Harmonics(*channels)

    return replace(
        model,
        coefficients=scale(model.coefficients, f),
        errors={k: scale(v, np.abs(f)) for k, v in model.errors.items()},
    )


def _model_filters(
    model,
    *,
    cutoff,
    transition_width,
    gaussian_length,
    definition,
    gaussian_radius,
    complete,
    truncate,
):
    """Return retained degree labels, applied factors and filtered model."""
    from ._degree_taper import _degree_taper
    from ._gaussian_width import _gaussian_width

    if type(truncate) is not bool:
        raise ValueError("Explicit truncation policy required")
    degrees, taper = _degree_taper(
        model.first_degree,
        model.degree,
        cutoff=cutoff,
        transition_width=transition_width,
    )
    _, gaussian = _gaussian_width(
        degrees, gaussian_length, definition=definition, radius=gaussian_radius
    )
    factors = taper * gaussian
    result = _degree_filter(model, degrees, factors, complete=complete)
    if truncate:
        result = result.select(max_degree=int(cutoff) + int(transition_width))
    return degrees, factors, result
