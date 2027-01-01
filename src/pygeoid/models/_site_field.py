"""Labelled static gravitational samples without normal-field subtraction."""

from dataclasses import replace

import numpy as np
from thegeodesy.fields import FieldSites
from thegeodesy.gravity import sample_harmonics

from ._model import GravityModel


def _site_field(model, sites, *, tide_system, mask, block_size=64):
    """Return harmonic potential/gradient samples and explicit missing mask.

    The model and geometry must have the same known body and frame. The
    returned mask is True for omitted outputs; original support is retained.
    """
    if not isinstance(model, GravityModel) or not isinstance(sites, FieldSites):
        raise TypeError("Expected model and FieldSites")
    if (
        model.frame is None
        or model.frame != sites.frame
        or model.body != sites.body
        or tide_system is None
        or tide_system != model.tide_system
    ):
        raise ValueError("Incompatible or unknown physical convention")
    m = np.asarray(mask)
    if np.ma.is_masked(mask) or m.dtype != bool or m.shape != (len(sites.ids),):
        raise ValueError("Invalid explicit site mask")
    result = sample_harmonics(
        model.coefficients,
        sites,
        body=model.body,
        gm=model.gm,
        reference_radius=model.radius,
        block_size=block_size,
    )
    # Carry the same omissions through to downstream observation selections.
    scalar, vector = result.field.samples, result.field.gradient
    field = replace(
        result.field,
        samples=replace(scalar, rows=replace(scalar.rows, mask=m)),
        gradient=replace(
            vector, components=tuple(replace(v, mask=m) for v in vector.components)
        ),
    )
    result = replace(
        result,
        field=field,
        inward=replace(result.inward, mask=m),
        magnitude=replace(result.magnitude, mask=m),
    )
    return result, m.copy()
