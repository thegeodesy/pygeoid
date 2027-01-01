"""Explicit alignment of two complete static fields."""

from dataclasses import dataclass

import numpy as np
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid

from ._model import GravityModel, _constant


def _align_pair(left, right, *, min_degree, max_degree, gm, radius, complete):
    """Select and rescale both operands without inferring any convention.

    complete is a caller assertion for each operand; source omission notes
    are also refused. No scientific validation of missing external evidence.
    """
    support = tuple(complete)
    if (
        not isinstance(left, GravityModel)
        or not isinstance(right, GravityModel)
        or len(support) != 2
        or any(flag is not True for flag in support)
    ):
        raise ValueError("Explicit complete model support required")
    if any(
        getattr(left, k) is None or getattr(left, k) != getattr(right, k)
        for k in ("body", "frame", "tide_system")
    ):
        raise ValueError("Incompatible or unknown model convention")
    for model in (left, right):
        if model.source is not None and any(
            "omitted" in note.lower() for note in model.source.notes
        ):
            raise ValueError("Ambiguous omitted support")
    if any(
        isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer))
        for v in (min_degree, max_degree)
    ):
        raise ValueError("Explicit integer band required")
    return tuple(
        m.select(min_degree=int(min_degree), max_degree=int(max_degree)).with_reference(
            gm=gm, radius=radius
        )
        for m in (left, right)
    )


@dataclass(frozen=True)
class _ComparisonSpecification:
    gm: u.Quantity
    radius: u.Quantity
    body: str
    frame: str
    tide_system: str
    normalisation: str
    min_degree: int
    max_degree: int
    ellipsoid: Ellipsoid
    complete: tuple[bool, bool]

    def __post_init__(self):
        object.__setattr__(self, "gm", _constant(self.gm, u.m**3 / u.s**2))
        object.__setattr__(self, "radius", _constant(self.radius, u.m))
        object.__setattr__(self, "complete", tuple(self.complete))


def _specified_pair(left, right, spec, *, reference_ellipsoid):
    """Validate explicit comparison metadata, retaining original identities."""
    if not isinstance(spec, _ComparisonSpecification) or not isinstance(
        spec.ellipsoid, Ellipsoid
    ):
        raise TypeError("Explicit comparison specification required")
    if spec.ellipsoid != reference_ellipsoid or spec.ellipsoid.body != spec.body:
        raise ValueError("Conflicting reference ellipsoid")
    if spec.normalisation != "4pi":
        raise ValueError("Require canonical normalisation")
    for model in (left, right):
        if (model.body, model.frame, model.tide_system) != (
            spec.body,
            spec.frame,
            spec.tide_system,
        ):
            raise ValueError("Incompatible conventions")
    aligned = _align_pair(
        left,
        right,
        min_degree=spec.min_degree,
        max_degree=spec.max_degree,
        gm=spec.gm,
        radius=spec.radius,
        complete=spec.complete,
    )
    return spec, (left, right), aligned
