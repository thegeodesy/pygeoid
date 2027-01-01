"""Disturbing potential on the same labelled model and normal supports."""

from typing import NamedTuple

import numpy as np
from scipy.sparse import diags
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.fields import ScalarSamples
from thegeodesy.gravity import centrifugal, normal_field
from thegeodesy.metrology import Quantity, propagate

from ._degree_zero import _degree_zero
from ._height_anomaly import _scalar_magnitude
from ._reference_settings import GravityReference
from ._site_observables import _SiteEvaluation


class _NormalDifference(NamedTuple):
    evaluation: _SiteEvaluation
    reference: GravityReference
    model_potential: ObservationVector
    normal_potential: ObservationVector
    raw: ObservationVector
    degree_zero: ObservationVector
    disturbing: ObservationVector
    datum: ObservationVector
    total: ObservationVector
    include_zero_degree: bool
    include_datum: bool


def _same_position(left, right):
    """Compare physical supports including their signed coordinate responses."""
    if (
        left.frame != right.frame
        or left.ellipsoid != right.ellipsoid
        or left.epoch != right.epoch
        or not np.array_equal(left.xyz.nominal.m_as(u.m), right.xyz.nominal.m_as(u.m))
    ):
        return False
    a, b = left.xyz.to(u.m).responses, right.xyz.to(u.m).responses
    return set(a) == set(b) and all(
        a[key].shape == b[key].shape and (a[key] != b[key]).nnz == 0 for key in a
    )


def _normal_values(sites, reference):
    """Evaluate released normal potentials at exact Cartesian supports."""
    if any(matrix.nnz for matrix in sites.xyz.responses.values()):
        raise ValueError("Supply measured normal potentials for uncertain positions")
    values = []
    for key in sites.ids:
        point = sites.points[key].position.confocal
        field = normal_field(
            point.latitude.nominal, point.axis.nominal, field=reference.field
        )
        values.append(field.gravity_potential.m_as(u.m**2 / u.s**2))
    return Quantity.exact(np.asarray(values) * u.m**2 / u.s**2)


def _normal_difference(
    evaluation,
    reference,
    *,
    include_zero_degree,
    include_datum,
    datum,
    w0,
    normal=None,
):
    """Subtract explicit normal gravity potential on the evaluated sites.

    Parameters
    ----------
    evaluation : _SiteEvaluation
        Existing labelled model evaluation. Its gravitational potential
        excludes rotation; add its declared centrifugal potential once.
    reference : GravityReference
        Matching normal surface, epoch, body, tide, rotation and datum.
        The harmonic expansion radius and GM need not equal the
        coefficient model's corresponding constants.
    include_zero_degree : bool
        Retain the physical residual monopole (GM*C00-GM_ref)/r in
        W-U, or remove it once. Require declared degree-zero support.
    include_datum : bool
        Include the separate potential datum contribution U0-W0 once
        in total. It is not an additive shift of the normal field.
    datum : str
        Caller declaration of the common datum identity, matching the
        reference. No datum conversion is inferred.
    w0 : pint.Quantity, Quantity or None
        Scalar target reference potential, in potential units, required
        when include_datum is True, otherwise None.
    normal : ScalarSamples, optional
        Caller-supplied total normal gravity potential at exactly these
        dated Cartesian supports, on the declared normal field, without
        added datum offsets. Required if coordinates carry uncertainty
        because the released closed normal field returns nominal values.
        All IDs must match; order may differ. If omitted, evaluate the
        exact positions using the released confocal normal field.

    Returns
    -------
    _NormalDifference
        Model and reference evidence and labelled potential channels in
        m²/s². Raw is W-U; degree_zero is the physical residual monopole;
        disturbing is raw with the selected monopole treatment; datum is
        the selected U0-W0 contribution or exact zero; total is their sum.
        Retain the union of the input masks in the difference channels.
        Supplied measured values retain their signed source responses.

    Notes
    -----
    Use actual Cartesian positions to locate the normal field; neither
    ellipsoidal height nor geocentric radius is a confocal semi-minor
    axis in general. The physical radial monopole uses geocentric
    radius, not ellipsoidal height plus expansion radius. Reference u0
    is a datum declaration, not a change to the closed normal field.
    Model and reference spin must agree nominally; declared normal
    constants are exact. A supplied normal field is caller evidence:
    matching supports alone cannot prove physical correctness. Direct
    subtraction of rounded already evaluated potentials cannot recover
    higher-degree detail lost before subtraction. For an internally
    evaluated spherical normal field and a pure model monopole, the
    residual is exactly the degree-zero expression, avoiding premature
    cancellation of separately rounded potentials.

    Examples
    --------
    >>> from thegeodesy.geometry import Ellipsoid, paired_sites
    >>> from thegeodesy.fields import FieldSites
    >>> from thegeodesy.gravity import LevelEllipsoid
    >>> from thegeodesy.numerics import Harmonics
    >>> from thegeodesy.referencing import Epoch
    >>> from pygeoid.models import GlobalGravityModel
    >>> e = Ellipsoid("S", "Earth", 2*u.m, 0)
    >>> t = Epoch(2451545, scale="tt")
    >>> field = LevelEllipsoid(e, 4*u.m**3/u.s**2, 0*u.rad/u.s)
    >>> ref = GravityReference(
    ...     field, radius=2*u.m, u0=2*u.m**2/u.s**2, epoch=t,
    ...     tide_system="zero-tide", datum="D", provenance="synthetic")
    >>> model = GlobalGravityModel(
    ...     name="S", body="Earth", frame="F", tide_system="zero-tide",
    ...     gm=6*u.m**3/u.s**2, radius=2*u.m, coefficients=Harmonics([1],[0]))
    >>> p = paired_sites(["p"], [0]*u.deg, [0]*u.deg, [0]*u.m,
    ...     ellipsoid=e, frame="F", epoch=t)
    >>> result = _normal_difference(
    ...     model.evaluate_sites(FieldSites({"p": p[0]}), tide_system="zero-tide",
    ...                          mask=[False], pole_longitudes={}),
    ...     ref, include_zero_degree=True, include_datum=True,
    ...     datum="D", w0=3*u.m**2/u.s**2)
    >>> result.total.values.nominal.magnitude.tolist()
    [0.0]
    """
    if not isinstance(evaluation, _SiteEvaluation) or not isinstance(
        reference, GravityReference
    ):
        raise TypeError("Expected evaluated sites and explicit normal reference")
    if type(include_zero_degree) is not bool or type(include_datum) is not bool:
        raise ValueError("Specify explicit degree-zero and datum choices")
    if not isinstance(datum, str) or not datum.strip() or datum != reference.datum:
        raise ValueError("Incompatible reference datum")
    if include_datum != (w0 is not None):
        raise ValueError("Supply W0 exactly when applying the datum contribution")

    sites = evaluation.sites
    model = evaluation.model
    if (
        sites.body != reference.ellipsoid.body
        or model.body != sites.body
        or model.frame != sites.frame
        or model.tide_system != reference.tide_system
        or any(
            p.position.ellipsoid != reference.ellipsoid for p in sites.points.values()
        )
        or any(epoch != reference.epoch for epoch in sites.epochs)
    ):
        raise ValueError("Incompatible body, frame, ellipsoid, tide or epoch")
    if model.first_degree != 0 or (
        model.source and any("omitted" in note.lower() for note in model.source.notes)
    ):
        raise ValueError("Explicit complete degree-zero support required")

    omega = evaluation.omega if evaluation.omega is not None else 0 * u.rad / u.s
    rate = omega.nominal if isinstance(omega, Quantity) else omega
    if rate != reference.omega:
        raise ValueError("Incompatible model and reference rotation")

    potential = u.m**2 / u.s**2
    ids = sites.ids
    grav = evaluation.gravitational_potential.take(ids, require_all=True)
    spin = centrifugal(sites, omega, body=model.body).samples.rows
    model_value = grav.values.to(potential) + spin.values.to(potential)

    if normal is None:
        normal_value = _normal_values(sites, reference)
        normal_mask = grav.mask
    else:
        if not isinstance(normal, ScalarSamples) or set(normal.sites.ids) != set(ids):
            raise ValueError("Incompatible normal sample identities")
        for key in ids:
            if not _same_position(
                sites.points[key].position, normal.sites.points[key].position
            ):
                raise ValueError("Incompatible dated normal sample support")
        aligned = normal.rows.take(ids, require_all=True)
        normal_value = aligned.values.to(potential)
        normal_mask = aligned.mask

    mask = tuple(np.logical_or(grav.mask, normal_mask).tolist())
    raw = model_value - normal_value
    radius = sites.radii.to(u.m)
    monopole = _degree_zero(model, reference.gm, radius.nominal)
    # d(M/r)/dr = -(M/r)/r; retain the signed coordinate responses
    # when excluding the monopole, rather than subtracting only its nominal.
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        gradient = -monopole.m_as(potential) / radius.nominal.m_as(u.m)
    zero = propagate(monopole, (radius, diags(gradient)))
    if (
        normal is None
        and reference.ellipsoid.flattening == 0
        and not model.coefficients.cosine[1:].any()
        and not model.coefficients.sine.any()
    ):
        # The internally evaluated spherical reference has zero spin,
        # and the complete model contains nothing beyond its monopole.
        # This is an exact identity, not rounding a small difference to
        # zero. Keep both original evaluated potential channels.
        raw = zero
    disturbing = raw if include_zero_degree else raw - zero

    if include_datum:
        target = w0 if isinstance(w0, Quantity) else Quantity.exact(w0)
        target = target.to(potential)
        _scalar_magnitude(target.nominal, potential)
        offset = Quantity.exact(reference.u0) - target
        offset = Quantity.stack(offset for _ in ids)
    else:
        offset = Quantity.exact(np.zeros(len(ids)) * potential)

    def rows(value, flags=mask):
        return ObservationVector(ids, value, flags)

    return _NormalDifference(
        evaluation,
        reference,
        rows(model_value, grav.mask),
        rows(normal_value, normal_mask),
        rows(raw),
        rows(zero),
        rows(disturbing),
        rows(offset),
        rows(disturbing + offset),
        include_zero_degree,
        include_datum,
    )
