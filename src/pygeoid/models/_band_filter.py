"""Explicit degree-only filtering without changing the retained band."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np
from thegeodesy.numerics import Harmonics

from ._degree_filter import _degree_filter
from ._degree_taper import _degree_taper
from ._model import GravityModel


def _band_filter(model, *, cutoff, transition_width, complete):
    """Return active labels, transfer weights and the filtered model."""
    degrees, weights = _degree_taper(
        model.first_degree,
        model.degree,
        cutoff=cutoff,
        transition_width=transition_width,
    )
    return degrees, weights, _degree_filter(model, degrees, weights, complete=complete)


@dataclass(frozen=True, slots=True)
class _DegreeCut:
    """Versioned, explicit cutoff with one transfer for all coefficient modes.

    Version 'icgem-barthelmes-eq6-v1' denotes the local interpretation
    of Barthelmes' equation (6) for positive transition width, or an
    inclusive hard cutoff for width zero. No service default is inferred.
    """

    cutoff: int
    transition_width: int
    version: str

    def __post_init__(self):
        if self.version != "icgem-barthelmes-eq6-v1":
            raise ValueError("Unsupported degree cut definition")
        _degree_taper(
            0, 2190, cutoff=self.cutoff, transition_width=self.transition_width
        )
        object.__setattr__(self, "cutoff", int(self.cutoff))
        object.__setattr__(self, "transition_width", int(self.transition_width))

    def apply(self, model, *, responses, complete):
        """Apply identical degree weights to the model and labelled signed modes."""
        if not isinstance(model, GravityModel):
            raise TypeError("Expected GravityModel")
        if not isinstance(responses, Mapping) or any(
            not isinstance(label, str)
            or not label.strip()
            or not isinstance(mode, Harmonics)
            or mode.degree != model.degree
            for label, mode in responses.items()
        ):
            raise ValueError("Expected labelled harmonic responses on model support")
        n, w, filtered = _band_filter(
            model,
            cutoff=self.cutoff,
            transition_width=self.transition_width,
            complete=complete,
        )
        modes = {}
        for label, mode in responses.items():
            # GravityModel enforces the same first degree and inactive zonal
            # sine support; signed modes are coefficients, not sigmas.
            response = replace(model, coefficients=mode, errors={})
            modes[label] = _degree_filter(
                response, n, w, complete=complete
            ).coefficients
        n.flags.writeable = False
        w.flags.writeable = False
        return _DegreeCutResult(self, n, w, filtered, modes)


class _DegreeCutResult(NamedTuple):
    specification: _DegreeCut
    degrees: np.ndarray
    weights: np.ndarray
    model: GravityModel
    responses: dict
