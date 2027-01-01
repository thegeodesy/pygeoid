"""Apply one explicit Gaussian transfer to an already aligned model."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType

import numpy as np
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from ._degree_filter import _degree_filter, _model_filters
from ._gaussian_width import _gaussian_width
from ._model import GravityModel


def _gaussian_filter(
    model, *, length, definition, radius, complete, identity, previous
):
    """Return filtered field and explicit caller-maintained filter history."""
    previous = tuple(previous)
    if not isinstance(identity, str) or not identity.strip() or previous:
        raise ValueError("Require an unfiltered field and explicit filter identity")
    degrees, weights, filtered = _model_filters(
        model,
        cutoff=model.degree,
        transition_width=0,
        gaussian_length=length,
        definition=definition,
        gaussian_radius=radius,
        complete=complete,
        truncate=False,
    )
    return degrees, weights, filtered, (*previous, identity)


@dataclass(frozen=True, slots=True, eq=False)
class _GaussianFieldResponses:
    """One Gaussian application with its original field and explicit transfer."""

    original: GravityModel
    filtered: GravityModel
    modes: Mapping[str, Harmonics]
    degrees: np.ndarray
    weights: np.ndarray
    length: u.Quantity
    definition: str
    radius: u.Quantity | None
    sigma: u.Quantity
    history: tuple[str, ...]


def _gaussian_field_responses(
    model, *, modes, length, definition, radius, complete, identity, previous
):
    """Filter a field and every explicitly labelled signed coefficient mode.

    Apply the same degree transfer to both channels of every mode. Preserve
    the original field and its separate formal/calibrated marginal errors,
    with the latter scaled by the absolute transfer in the filtered model.
    Mode identities are unchanged; the caller owns any source covariance.
    Width, units, metric conversion radius (if applicable), sigma and the
    realised spectral transfer are retained alongside the filter identity.
    The caller must declare prior filtering; repeated application to a
    previously filtered field is not silently permitted.
    """
    if not isinstance(model, GravityModel):
        raise TypeError("Expected an original GravityModel")
    if not isinstance(modes, Mapping) or any(
        not isinstance(k, str)
        or not k.strip()
        or not isinstance(h, Harmonics)
        or h.degree != model.degree
        for k, h in modes.items()
    ):
        raise ValueError("Expected aligned labelled harmonic modes")
    n, transfer, filtered, history = _gaussian_filter(
        model,
        length=length,
        definition=definition,
        radius=radius,
        complete=complete,
        identity=identity,
        previous=previous,
    )
    filtered_modes = {
        key: _degree_filter(
            replace(model, coefficients=mode, errors={}),
            n,
            transfer,
            complete=complete,
        ).coefficients
        for key, mode in modes.items()
    }
    sigma, _ = _gaussian_width(n, length, definition=definition, radius=radius)
    n.setflags(write=False)
    transfer.setflags(write=False)
    return _GaussianFieldResponses(
        model,
        filtered,
        MappingProxyType(filtered_modes),
        n,
        transfer,
        length,
        definition,
        radius,
        sigma,
        history,
    )
