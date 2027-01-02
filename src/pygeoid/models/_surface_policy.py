"""Resolve heights for explicitly named terrestrial gravity functionals."""

from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.referencing import Epoch
from thegeodesy.referencing.heights import Height, HeightOffset, VerticalReference

from ._gravity import _ids
from ._topographic_samples import _resolve_computation_heights


class _QuantityHeight(NamedTuple):
    quantity: str
    surface: str
    requested_height: ObservationVector
    actual_height: ObservationVector
    reference: VerticalReference
    body: str
    frame: str
    epoch: Epoch


_SURFACES = {
    "gravity_earth": "physical",
    "gravity_disturbance": "physical",
    "gravity_anomaly": "physical",
    "height_anomaly": "physical",
    "gravity_ell": "requested",
    "gravitation_ell": "requested",
    "gravitation": "requested",
    "potential_ell": "requested",
    "gravity_disturbance_sa": "requested",
    "gravity_anomaly_sa": "requested",
    "height_anomaly_ell": "requested",
    "second_r_derivative": "requested",
    "gravity_anomaly_cl": "geoid",
    "geoid": "ellipsoid",
}


def _resolve_evaluation_heights(
    ids,
    quantities,
    *,
    target,
    body,
    frame,
    epoch,
    requested,
    physical=None,
    geoid=None,
):
    """Return requested and actual ellipsoidal heights per named quantity.

    All inputs refer to the same Earth-fixed frame, scalar coordinate epoch
    and geodetic normals; heights increase outwards from the ellipsoid.
    The caller declares that common support (by matching ordered IDs), and
    the target vertical datum and tide system; no operation transforms a
    coordinate, propagates an epoch, or changes a tide system.

    Requested and physical are tuples (IDs, length vector, VerticalReference,
    missing mask), as accepted by the effective height resolver. Requested
    denotes the user-selected ellipsoidal height (or a scalar Height);
    physical denotes the
    supplied real terrain/observation height, either orthometric or already
    ellipsoidal. A geoid tuple (IDs, HeightOffset, missing mask) specifies
    the signed separation N=h-H, from an orthometric to the target
    ellipsoidal reference. Orthometric physical heights require this term;
    already ellipsoidal physical heights never receive it again.

    The ICGEM-style physical functionals use the physical surface (signed
    negative elevations retained), while *_ell and spherical-approximation
    quantities listed here use requested ellipsoidal heights. Classical
    anomaly uses H=0, so h=N at the geoid. The geoid-undulation approximation
    uses the ellipsoid (h=0) as its harmonic evaluation support, not the
    geoid itself; this is only its height policy, not the terrain correction.
    These are distinct from one another even when a requested height is zero.

    Returns an ordered tuple of records with requested and actual labelled
    ObservationVectors in metres, each with its own mask. An unavailable
    requested height does not invalidate a fixed ellipsoid or physical
    evaluation, and an unavailable physical height does not mask requested
    heights. Missing conversion inputs are never filled with zero; numeric
    placeholders at masked sites are not heights. Unsupported names, missing
    required sources, unknown datums, or incompatible labels raise errors.
    No harmonic values or reference-field/telluroid heights are computed.

    >>> reference = VerticalReference("ellipsoidal", "F ellipsoid", "zero-tide")
    >>> result = _resolve_evaluation_heights(
    ...     ("P",), ("gravity_ell", "geoid"), target=reference,
    ...     body="Earth", frame="F", epoch=Epoch(2451545, scale="tt"),
    ...     requested=Height(12*u.m, reference))
    >>> [r.actual_height.values.nominal.magnitude.tolist() for r in result]
    [[12.0], [0.0]]
    """
    ids = _ids(ids)
    quantities = _ids(quantities)
    if (
        body != "Earth"
        or not isinstance(frame, str)
        or not frame
        or frame.strip() != frame
        or not isinstance(epoch, Epoch)
        or epoch.shape != ()
        or not isinstance(target, VerticalReference)
        or target.kind != "ellipsoidal"
        or target.tide is None
    ):
        raise ValueError("Expected declared Earth geometry, epoch and tide convention")
    if any(q not in _SURFACES for q in quantities):
        raise ValueError("Unsupported quantity height convention")

    def signed(samples, conversion=None):
        if samples is None:
            raise ValueError("Required height samples are missing")
        return _resolve_computation_heights(
            ids,
            target=target,
            policy="topography",
            topography=samples,
            offset=0 * u.m,
            geoid=conversion,
            surface="signed",
        ).samples

    given = (
        _resolve_computation_heights(
            ids, policy="fixed", target=target, fixed=requested
        ).samples
        if isinstance(requested, Height)
        else signed(requested)
    )
    heights = {"requested": given}
    for quantity in quantities:
        surface = _SURFACES[quantity]
        if surface in heights:
            continue
        if surface == "ellipsoid":
            heights[surface] = _resolve_computation_heights(
                ids, policy="ellipsoid", target=target
            ).samples
        elif surface == "geoid":
            if geoid is None or not isinstance(geoid[1], HeightOffset):
                raise ValueError("Required geoid separation is missing")
            source = geoid[1].source
            if source.tide is None or source.tide != target.tide:
                raise ValueError("Geoid tide convention must match target")
            heights[surface] = signed(
                (ids, np.zeros(len(ids)) * u.m, source, [False] * len(ids)),
                geoid,
            )
        else:
            if physical is None:
                raise ValueError("Required physical heights are missing")
            reference = physical[2]
            if not isinstance(reference, VerticalReference) or (
                reference.tide is None or reference.tide != target.tide
            ):
                raise ValueError("Physical tide convention must match target")
            heights[surface] = signed(
                physical, geoid if reference.kind == "orthometric" else None
            )

    return tuple(
        _QuantityHeight(
            quantity,
            _SURFACES[quantity],
            given,
            heights[_SURFACES[quantity]],
            target,
            body,
            frame,
            epoch,
        )
        for quantity in quantities
    )
