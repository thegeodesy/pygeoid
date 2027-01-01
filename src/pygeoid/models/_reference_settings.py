"""Resolve normal-reference metadata without evaluating the normal field."""

from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in

from ._model_pair import _ComparisonSpecification, _specified_pair
from ._profile import GravityProfile


class _ResolvedReference(NamedTuple):
    comparison: _ComparisonSpecification
    ellipsoid: object
    omega: u.Quantity
    u0: u.Quantity
    datum: str
    provenance: str


def _reference_settings(
    profile, spec, *, ellipsoid, omega, u0, datum, expected_datum, provenance
):
    """Require an explicit matching normal surface and reference datum."""
    if (
        not isinstance(profile, GravityProfile)
        or not isinstance(spec, _ComparisonSpecification)
        or ellipsoid != spec.ellipsoid
        or ellipsoid != profile.path.ellipsoid
        or (profile.model.body, profile.sites.frame, profile.model.tide_system)
        != (spec.body, spec.frame, spec.tide_system)
        or profile.model.gm != spec.gm
        or profile.model.radius != spec.radius
        or not isinstance(datum, str)
        or not datum.strip()
        or datum != expected_datum
        or not isinstance(provenance, str)
        or not provenance.strip()
    ):
        raise ValueError("Conflicting explicit reference settings")
    _specified_pair(profile.model, profile.model, spec, reference_ellipsoid=ellipsoid)
    values = []
    for q, unit in ((omega, u.rad / u.s), (u0, u.m**2 / u.s**2)):
        v = magnitude_in(q, unit)
        if (
            np.ma.is_masked(v)
            or np.ndim(v)
            or np.asarray(v).dtype.kind not in "fiu"
            or not np.isfinite(v)
        ):
            raise ValueError("Invalid scalar reference quantity")
        values.append(float(v) * unit)
    if (
        values[0].magnitude < 0
        or values[1].magnitude <= 0
        or (profile.omega is not None and profile.omega != values[0])
    ):
        raise ValueError("Conflicting rotation or potential")
    return _ResolvedReference(spec, ellipsoid, *values, datum, provenance)
