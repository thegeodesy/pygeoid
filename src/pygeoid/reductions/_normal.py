"""Comparison of measured gravity with an explicit normal field."""

from dataclasses import KW_ONLY, dataclass
from dataclasses import field as component

import numpy as np
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.fields import FieldSites
from thegeodesy.gravity import GRS80, LevelEllipsoid, normal_field, normal_gravity
from thegeodesy.metrology import Quantity

from pygeoid.models import GravitySurvey


@dataclass(frozen=True, slots=True, eq=False)
class NormalGravityReduction:
    r"""Subtract normal gravity once at each declared comparison point.

    Parameters
    ----------
    survey : GravitySurvey
        Original gravity observations with latitude and height. Supply
        coordinates consistent with the chosen field and reference frame.
    comparison : {'disturbance', 'orthometric-proxy'}
        Use ellipsoidal height for a disturbance at the observation point,
        or explicitly substitute orthometric height in the normal field.
    law : {'closed', 'latitude', 'equator', 'linear'}
        Normal gravity law in `thegeodesy.gravity.normal_gravity`. Use the
        closed field or specify a near-surface Earth approximation for
        replay. The two second-order series differ at nonzero height.
    field : LevelEllipsoid, default GRS80
        Reference field with fixed parameters.

    Attributes
    ----------
    signed_term : ObservationVector
        Additive contribution of the normal field in mGal, including its
        height dependence. Both output vectors retain all IDs and flags.
    result : ObservationVector
        Observed gravity plus the signed term in mGal. Signed responses
        to latitude, height and gravity propagate to first order, with
        common sources and incomplete uncertainties retained.

    Raises
    ------
    TypeError, ValueError
        For reduced input, incompatible height kind, unsupported law,
        invalid field or coordinates outside the model domain.

    Notes
    -----
    With geodetic latitude :math:`\varphi` and positive downward gravity,

    .. math::

       c=-\gamma(\varphi,z),\qquad b=g+c.

    For a disturbance :math:`z=h` is the ellipsoidal height. Setting
    :math:`z=H` uses orthometric height as a proxy for the comparison
    height. This approximation neither determines a telluroid height
    nor continues observed gravity to the geoid. Its model error is
    outside the propagated uncertainty. No frame, permanent tide,
    atmospheric or terrain correction is made. The height dependence
    is already included, so a further free-air correction would duplicate it.

    Subtract in the original unit of the observation model to preserve
    shared responses through display unit conversions. For the linear
    law express the derivative in observation units per metre before
    propagating the height uncertainty. Independently rounded inputs
    may retain small unresolved responses.

    References
    ----------
    Barthelmes, F. (2013), Definition of Functionals of the Geopotential,
    equations 27, 30 and 31. https://icgem.gfz.de/docs/str-0902-revised.pdf
    NIMA (2000), TR8350.2, third edition, equation 4-3 (latitude series).

    Examples
    --------
    >>> from thegeodesy import u
    >>> from thegeodesy.data import ObservationVector
    >>> from thegeodesy.metrology import Quantity
    >>> from thegeodesy.referencing.heights import Height, VerticalReference
    >>> from pygeoid.models import GravitySurvey
    >>> from pygeoid.reductions import NormalGravityReduction
    >>> point = GravitySurvey(
    ...     ObservationVector(("P",), Quantity([978150]*u.mGal)),
    ...     Quantity([38]*u.deg), Quantity([-105]*u.deg),
    ...     Height([6]*u.km, VerticalReference("ellipsoidal", "GRS80", None)),
    ...     "Synthetic gravity at flight altitude",
    ... )
    >>> reduction = NormalGravityReduction(
    ...     point, comparison="disturbance", law="latitude"
    ... )
    >>> round(float(reduction.result.values.nominal.m_as(u.mGal)[0]), 3)
    6.079
    """

    survey: GravitySurvey
    _: KW_ONLY
    comparison: str
    law: str
    field: LevelEllipsoid = GRS80
    signed_term: ObservationVector = component(init=False)
    result: ObservationVector = component(init=False)

    def __post_init__(self):
        if not isinstance(self.survey, GravitySurvey):
            raise TypeError("Supply unreduced observations as a GravitySurvey")
        if not isinstance(self.field, LevelEllipsoid):
            raise TypeError("Expected a level ellipsoid")
        kind = self.survey.height.reference.kind
        if not isinstance(self.comparison, str) or (self.comparison, kind) not in (
            ("disturbance", "ellipsoidal"),
            ("orthometric-proxy", "orthometric"),
        ):
            raise ValueError("Specify a comparison compatible with the height kind")

        g = self.survey.gravity
        unit = g.values.original_unit
        normal = normal_gravity(
            self.survey.latitude,
            ellipsoidal_height=self.survey.height.values,
            field=self.field,
            law=self.law,
            unit=unit,
        )
        if np.any(normal.nominal.magnitude <= 0):
            raise ValueError("The selected law gives nonpositive normal gravity")

        change = -normal
        residual = (g.values.to(unit) + change).to(u.mGal)
        object.__setattr__(
            self, "signed_term", ObservationVector(g.ids, change.to(u.mGal), g.mask)
        )
        object.__setattr__(self, "result", ObservationVector(g.ids, residual, g.mask))

    def record(self):
        """Return a mapping suitable for `thegeodesy.data.records.save_record`.

        Include the input edition where supplied, all paired observations,
        comparison rule, field parameters, signed term and result. Save the
        mapping together to retain shared sources. This method performs no
        file access. Serialising the mapping embeds every observation.
        """
        return {
            "schema": "normal-gravity-reduction/1",
            "source": self.survey.source,
            "processing": self.survey.processing,
            "observed": self.survey.gravity,
            "latitude": self.survey.latitude,
            "longitude": self.survey.longitude,
            "height": self.survey.height,
            "comparison": self.comparison,
            "law": self.law,
            "field": {
                "surface": self.field.surface,
                "gm_m3_s2": float(self.field.gm.m_as(u.m**3 / u.s**2)),
                "omega_rad_s": float(self.field.omega.m_as(u.rad / u.s)),
                "j2": self.field.j2,
            },
            "signed_term": self.signed_term,
            "result": self.result,
        }


@dataclass(frozen=True, slots=True)
class _NormalEvaluation:
    """Explicit reference and ordered normal quantities at the given sites."""

    sites: FieldSites
    field: LevelEllipsoid
    potential: ObservationVector
    gravity: ObservationVector


def _normal_quantities(sites, *, field, frame):
    """Evaluate total normal potential and gravity magnitude at labelled sites.

    Supply positions at the actual ellipsoidal heights, with the same surface
    as the level ellipsoid and an explicit body-fixed frame whose polar axis
    is the rotation axis of the normal field. No height substitution, frame
    transform, Earth preset or near-surface approximation is made. Output
    preserves site IDs, coordinate epochs, field rotation and SI units.

    Only exact coordinates are supported: the released confocal potential
    evaluator has no signed-coordinate uncertainty propagation. Below the
    reference surface, its formula is a mathematical continuation.
    """
    if not isinstance(sites, FieldSites) or not isinstance(field, LevelEllipsoid):
        raise TypeError("Expected FieldSites and explicit LevelEllipsoid")
    if frame != sites.frame or any(
        site.position.ellipsoid != field.surface for site in sites.points.values()
    ):
        raise ValueError("Require the declared frame and normal-field surface")
    if any(site.position.xyz.responses for site in sites.points.values()):
        raise NotImplementedError("Normal potential uncertainty is not supported")
    coords = [sites.points[key].position.confocal for key in sites.ids]
    beta = np.array([p.latitude.nominal.m_as(u.rad) for p in coords]) * u.rad
    axis = np.array([p.axis.nominal.m_as(u.m) for p in coords]) * u.m
    values = normal_field(beta, axis, field=field)
    return _NormalEvaluation(
        sites,
        field,
        ObservationVector(sites.ids, Quantity.exact(values.gravity_potential)),
        ObservationVector(sites.ids, Quantity.exact(values.gravity)),
    )
