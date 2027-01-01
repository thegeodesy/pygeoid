"""Label surface and supplied telluroid normal-field evaluation points."""

from collections.abc import Mapping, Set
from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.fields import FieldSites
from thegeodesy.geometry import paired_sites
from thegeodesy.gravity import LevelEllipsoid
from thegeodesy.metrology import Quantity
from thegeodesy.referencing import Epoch
from thegeodesy.referencing.heights import Height

from pygeoid.models import GravitySurvey

from ._normal import _normal_quantities, _NormalEvaluation


def _mask(value, size):
    if (
        np.ma.isMaskedArray(value)
        or np.asarray(value).dtype != bool
        or np.shape(value) != (size,)
    ):
        raise ValueError("Expected an explicit aligned elevation mask")
    return np.asarray(value, dtype=bool).copy()


class _SurfacePair(NamedTuple):
    surface: GravitySurvey
    telluroid_height: Height
    surface_missing: tuple[bool, ...]
    telluroid_missing: tuple[bool, ...]
    field: LevelEllipsoid
    frame: str
    epoch: Epoch
    normal_p: _NormalEvaluation | None
    normal_q: _NormalEvaluation | None
    signed_p: ObservationVector
    signed_q: ObservationVector
    disturbance: ObservationVector
    anomaly: ObservationVector
    height_difference: ObservationVector


def _normal_at(survey, height, missing, *, field, frame, epoch):
    """Evaluate just available coordinates, retaining their actual support."""
    take = np.flatnonzero(~missing)
    if not take.size:
        return None
    ids = tuple(survey.gravity.ids[i] for i in take)
    coords = tuple(q[take] for q in (survey.latitude, survey.longitude, height.values))
    # This evaluator does not propagate coordinate uncertainty. Refuse to
    # discard it even if the nominal geometry would be evaluable.
    if any(any(r.nnz for r in q.responses.values()) for q in coords):
        raise NotImplementedError("Normal potential coordinate uncertainty unsupported")
    points = paired_sites(
        ids, *coords, ellipsoid=field.surface, frame=frame, epoch=epoch
    )
    return _normal_quantities(
        FieldSites(dict(zip(ids, points, strict=True))), field=field, frame=frame
    )


def _surface_pair(survey, *, surface_missing, telluroid, field, frame, epoch):
    """Pair gravity at the supplied surface P with normal gravity at P and Q.

    Parameters
    ----------
    survey : GravitySurvey
        Downward-positive measured gravity at surface P with signed
        ellipsoidal height and explicit vertical reference. Observation IDs
        label the order, not evidence of a height conversion.
    surface_missing : iterable of bool
        True for unavailable P elevation. A zero with flag False is a valid
        ellipsoidal surface observation.
    telluroid : tuple
        (ordered observation IDs, Height, missing flags). Supplied actual
        ellipsoidal heights of Q along P's geodetic normal. Must use the
        same explicit ellipsoidal datum and tide convention as P. A supplied
        normal or orthometric height alone is not an ellipsoidal evaluation
        coordinate. Resolve that conversion independently before this call.
    field : LevelEllipsoid
        Explicit normal field for both points.
    frame : str
        Caller-declared body-fixed frame of the supplied coordinates.
    epoch : Epoch
        Scalar coordinate epoch, the same for both points.

    Returns
    -------
    _SurfacePair
        Original survey, supplied Q heights, both original elevation masks,
        field/frame/epoch; actual normal evaluations at available P and Q
        (including labelled positions, full normal potential and gravity).
        Signed additive normal terms and disturbance g(P)-gamma(P), anomaly
        g(P)-gamma(Q), and signed height difference h(P)-h(Q), all in source
        observation order. Terms in m/s²; height difference in metres.
        Missing evaluations have explicit masks and zero normal-term
        placeholders; derived gravity rows retaining the original measured
        payload are masked rather than interpreted as corrected observations.

    Notes
    -----
    Reuse the existing exact confocal normal-field evaluation; no height
    proxy, normal height substitution, frame, tide or date conversion.
    This is a comparison with a **supplied** Q, not a telluroid solver:
    U(Q)=W(P) must be established independently by the caller before
    interpreting the gravity difference as a physical anomaly. Coordinate
    uncertainty at evaluated sites is unsupported by this particular normal
    evaluator; measured gravity's signed source responses are retained.
    A missing P elevation excludes both reductions; a missing Q excludes
    only the telluroid reduction. Original gravity acceptance is separate.
    """
    if (
        not isinstance(survey, GravitySurvey)
        or not isinstance(field, LevelEllipsoid)
        or not isinstance(frame, str)
        or not frame.strip()
        or not isinstance(epoch, Epoch)
        or epoch.shape
        or survey.height.reference.kind != "ellipsoidal"
        or survey.height.reference.tide is None
    ):
        raise ValueError("Require explicit ellipsoidal surface, datum, frame and epoch")
    labels, height_q, q_missing = telluroid
    ids = survey.gravity.ids
    if (
        isinstance(labels, (str, bytes, Mapping, Set))
        or tuple(labels) != ids
        or not isinstance(height_q, Height)
        or height_q.reference != survey.height.reference
        or height_q.values.nominal.shape != (len(ids),)
    ):
        raise ValueError(
            "Mismatched telluroid identity or ellipsoidal height reference"
        )
    p_missing, q_missing = _mask(surface_missing, len(ids)), _mask(q_missing, len(ids))
    # A supplied Q is paired to an available P; no phantom point at a missing
    # elevation. Evaluate normal geometry independently of gravity acceptance.
    q_unavailable = p_missing | q_missing
    p = _normal_at(
        survey, survey.height, p_missing, field=field, frame=frame, epoch=epoch
    )
    q = _normal_at(
        survey, height_q, q_unavailable, field=field, frame=frame, epoch=epoch
    )
    unit = u.m / u.s**2
    observed = survey.gravity.values.to(unit)

    def correction(evaluation, missing):
        normal = np.zeros(len(ids))
        if evaluation is not None:
            normal[~missing] = -evaluation.gravity.values.nominal.m_as(unit)
        term = Quantity.exact(normal * unit)
        return (
            ObservationVector(ids, term, missing),
            ObservationVector(
                ids, observed + term, missing | np.asarray(survey.gravity.mask)
            ),
        )

    signed_p, disturbance = correction(p, p_missing)
    signed_q, anomaly = correction(q, q_unavailable)
    return _SurfacePair(
        survey,
        height_q,
        tuple(p_missing),
        tuple(q_missing),
        field,
        frame,
        epoch,
        p,
        q,
        signed_p,
        signed_q,
        disturbance,
        anomaly,
        ObservationVector(
            ids, survey.height.values.to(u.m) - height_q.values.to(u.m), q_unavailable
        ),
    )
