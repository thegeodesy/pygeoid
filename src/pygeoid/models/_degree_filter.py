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


def _filtered_difference(
    left, right, *, filters, right_filters=None, mode, paired_modes, complete
):
    """Compare aligned fields or filter their residual in declared order.

    Each filter is a (degrees, factors) pair. In 'residual' mode only one
    common sequence is supplied; in 'separate' mode both sequences are
    explicit (possibly empty). Paired modes map a shared source label to
    signed left and right Harmonics responses. No paired covariance is
    inferred from the model's marginal errors.
    """
    from collections.abc import Mapping, Set

    complete = tuple(complete)
    if (
        not isinstance(left, GravityModel)
        or not isinstance(right, GravityModel)
        or len(complete) != 2
        or any(flag is not True for flag in complete)
    ):
        raise ValueError("Explicit complete paired support required")
    for key in (
        "body",
        "frame",
        "tide_system",
        "gm",
        "radius",
        "degree",
        "first_degree",
    ):
        if getattr(left, key) is None or getattr(left, key) != getattr(right, key):
            raise ValueError("Inputs must already be aligned")
    if any(
        m.source and any("omitted" in note.lower() for note in m.source.notes)
        for m in (left, right)
    ):
        raise ValueError("Omitted support")
    if (
        (mode == "residual" and right_filters is not None)
        or (mode == "separate" and right_filters is None)
        or mode not in ("residual", "separate")
    ):
        raise ValueError("Incompatible filtering declaration")
    if not isinstance(paired_modes, Mapping) or any(
        not isinstance(key, str) or not key.strip() for key in paired_modes
    ):
        raise ValueError("Expected labelled paired responses")

    def chain(spec):
        if isinstance(spec, (str, bytes, Mapping, Set)):
            raise ValueError("Expected ordered filter sequence")
        return tuple(spec)

    a_filters = chain(filters)
    b_filters = chain(right_filters) if mode == "separate" else ()

    def difference(a, b):
        with np.errstate(over="ignore", invalid="ignore"):
            c = a.coefficients.cosine - b.coefficients.cosine
            s = a.coefficients.sine - b.coefficients.sine
        if not np.isfinite(c).all() or not np.isfinite(s).all():
            raise ValueError("Unrepresentable coefficient residual")
        return replace(
            a,
            name=f"{left.name} minus {right.name}",
            source=None,
            coefficients=Harmonics(c, s),
            errors={},
        )

    def filtered(model, operations):
        for degrees, factors in operations:
            model = _degree_filter(model, degrees, factors, complete=True)
        return model

    def combine(a, b):
        if mode == "residual":
            return filtered(difference(a, b), a_filters)
        return difference(filtered(a, a_filters), filtered(b, b_filters))

    result = combine(replace(left, errors={}), replace(right, errors={}))
    responses = {}
    for label, pair in paired_modes.items():
        if (
            not isinstance(pair, (tuple, list))
            or len(pair) != 2
            or any(
                not isinstance(h, Harmonics) or h.degree != left.degree for h in pair
            )
        ):
            raise ValueError("Expected both signed response fields")
        responses[label] = combine(
            replace(left, coefficients=pair[0], errors={}),
            replace(right, coefficients=pair[1], errors={}),
        ).coefficients
    return result, responses
