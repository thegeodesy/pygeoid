"""Labelled gravity disturbances and anomalies on declared point surfaces."""

from dataclasses import dataclass

import numpy as np
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.fields import FieldSites
from thegeodesy.gravity import normal_gravity
from thegeodesy.metrology import Quantity

from pygeoid.models import GlobalGravityModel, GravityReference

from ._point_anomaly import _compare_point_anomalies

_ACC = u.m / u.s**2


@dataclass(frozen=True, slots=True, eq=False)
class GravityAnomaly:
    r"""Gravity differences at a labelled observation and reference surface.

    Construct with `from_sites`. All four gravity differences are labelled
    `ObservationVector` objects in the requested acceleration unit (default
    mGal), positive down. The original sites and the effective spherical
    sites are retained separately.

    Attributes
    ----------
    disturbance, anomaly : ObservationVector
        Magnitude differences at the supplied height :math:`h`: respectively
        :math:`g(h)-\gamma(h)` and :math:`g(h)-\gamma(h-\zeta)`.
    spherical_disturbance, spherical_anomaly : ObservationVector
        At zero ellipsoidal height, respectively :math:`-T_r` and
        :math:`-T_r-2T/r`, where :math:`T_r` is positive outwards.
    height_anomaly, shifted_height : ObservationVector
        Linear Bruns height anomaly and the independently evaluated normal
        comparison height, both in metres. The latter is not an iterated
        equal-potential telluroid solution.
    sites, spherical_sites : FieldSites
        Requested observation coordinates and effective zero-height
        coordinates at the same geodetic latitudes and longitudes.
    reference : GravityReference
        Normal-field and matching datum declaration.

    Notes
    -----
    The magnitude differences include gravity tilt; they are not differences
    of downward components. At the level surface the normal gravity vector
    is along the ellipsoidal normal, so its radial component uses the
    geodetic-to-geocentric tilt. Rotation cancels from the disturbing field
    but remains in both actual and normal gravity magnitudes. The spherical
    formulae are approximations, even though the radial derivative and the
    potential on that surface use the closed normal field. No terrain,
    atmospheric, tide, or datum conversion is performed; evaluating at zero
    height may mathematically continue the external model inside masses.

    Examples
    --------
    >>> from thegeodesy import u
    >>> from thegeodesy.fields import FieldSites
    >>> from pygeoid.models import GlobalGravityModel, GravityReference
    >>> from thegeodesy.geometry import Ellipsoid, paired_sites
    >>> from thegeodesy.gravity import LevelEllipsoid
    >>> from thegeodesy.numerics import Harmonics
    >>> from thegeodesy.referencing import Epoch
    >>> from pygeoid.reductions import GravityAnomaly
    >>> e = Ellipsoid("S", "Earth", 2*u.m, 0)
    >>> t = Epoch(2451545, scale="tt")
    >>> field = LevelEllipsoid(e, 4*u.m**3/u.s**2, 0*u.rad/u.s)
    >>> ref = GravityReference(
    ...     field, radius=2*u.m, u0=2*u.m**2/u.s**2, epoch=t,
    ...     tide_system="zero-tide", datum="D", provenance="synthetic")
    >>> model = GlobalGravityModel(
    ...     name="S", body="Earth", frame="F", tide_system="zero-tide",
    ...     gm=5*u.m**3/u.s**2, radius=2*u.m, coefficients=Harmonics([1],[0]))
    >>> points = paired_sites(["p"], [0]*u.deg, [0]*u.deg, [2]*u.m,
    ...     ellipsoid=e, frame="F", epoch=t)
    >>> result = GravityAnomaly.from_sites(
    ...     model, FieldSites({"P": points[0]}), reference=ref, datum="D",
    ...     mask=[False], pole_longitudes={})
    >>> round(float(result.spherical_anomaly.values.nominal.m_as(u.mGal)[0]))
    -25000
    """

    sites: FieldSites
    spherical_sites: FieldSites
    reference: GravityReference
    disturbance: ObservationVector
    anomaly: ObservationVector
    spherical_disturbance: ObservationVector
    spherical_anomaly: ObservationVector
    height_anomaly: ObservationVector
    shifted_height: ObservationVector

    @classmethod
    def from_sites(
        cls,
        model,
        sites,
        *,
        reference,
        datum,
        mask,
        pole_longitudes,
        w0=None,
        unit=u.mGal,
        block_size=64,
    ):
        r"""Evaluate a complete global model and normal field at labelled sites.

        Parameters
        ----------
        model : GlobalGravityModel
            Complete gravity model with declared body, frame and tide system.
        sites : FieldSites
            Dated ellipsoidal positions at physical observation heights.
            Coordinates must be exact for the closed normal potential.
        reference : GravityReference
            Compatible normal field and datum, including rotation and epoch.
        datum : str
            Explicit datum identity matching the reference.
        mask, pole_longitudes, block_size
            As in `GlobalGravityModel.evaluate_sites`.
        w0 : pint.Quantity or Quantity, optional
            Target potential in m²/s². If supplied, add the offset U0-W0
            once to Bruns' height anomaly only; the spherical formulae
            retain physical T. By default no datum contribution is added.
        unit : pint.Unit, default u.mGal
            Output acceleration unit (mGal or m/s²).

        Returns
        -------
        GravityAnomaly
            Labelled gravity differences, original and effective surfaces,
            normal comparison height and signed first-order responses.

        Raises
        ------
        TypeError, ValueError
            Incompatible geometry, reference, units, incomplete degree-zero
            support or a nonpositive normal gravity magnitude.
        """
        if not isinstance(model, GlobalGravityModel):
            raise TypeError("Expected GlobalGravityModel")
        if not isinstance(sites, FieldSites) or not isinstance(
            reference, GravityReference
        ):
            raise TypeError("Expected labelled sites and GravityReference")
        if unit not in (u.mGal, _ACC):
            raise ValueError("Expected mGal or m/s²")
        # The shared labelled height helper evaluates W-U and gamma at its
        # chosen support and checks degree zero, datum, epoch, frame and tide.
        kw = dict(
            reference=reference,
            include_zero_degree=True,
            include_datum=w0 is not None,
            datum=datum,
            w0=w0,
            mask=mask,
            pole_longitudes=pole_longitudes,
            block_size=block_size,
        )
        point = model.height_anomaly_sites(sites, at_zero=False, **kw)
        zeta = point.total
        shifted = point.effective_height.values - zeta.values
        latitudes = Quantity.stack(
            sites.points[k].position.geodetic.latitude for k in sites.ids
        )
        gamma_q = normal_gravity(
            latitudes,
            ellipsoidal_height=shifted,
            field=reference.field,
            law="closed",
            unit=_ACC,
        )
        if not np.isfinite(gamma_q.nominal.magnitude).all() or np.any(
            gamma_q.nominal.magnitude <= 0
        ):
            raise ValueError("Shifted normal gravity must be positive and finite")
        actual = point.residual.evaluation.gravity().values.to(_ACC)
        gamma = point.normal_gravity.values.to(_ACC)

        surface = model.height_anomaly_sites(
            sites, at_zero=True, **(kw | dict(include_datum=False, w0=None))
        )
        effective = surface.residual.evaluation.sites
        total = surface.residual.evaluation.total_acceleration
        # At the level surface, gamma is exactly normal to the ellipsoid.
        # Project the NED disturbing vector in the inward radial direction.
        tilt = np.array(
            [
                (
                    effective.points[k].position.geodetic.latitude.nominal
                    - effective.points[k].position.spherical.latitude.nominal
                ).m_as(u.rad)
                for k in effective.ids
            ]
        )
        north, east, down = (row.values.to(_ACC) for row in total.components)
        surface_gamma = surface.normal_gravity.values.to(_ACC)
        inward = north * np.sin(tilt) + (down - surface_gamma) * np.cos(tilt)
        potential = surface.residual.raw.values
        radius = effective.radii.to(u.m)
        measured_anomaly = inward - 2 * potential / radius
        # Reuse the existing nominal point helper's sign convention and
        # validation; retain responses from the signed measured operations.
        ids = effective.ids
        vectors = np.column_stack([q.nominal.magnitude for q in (north, east, down)])
        normal = np.column_stack(
            [np.zeros(len(ids)), np.zeros(len(ids)), surface_gamma.nominal.magnitude]
        )
        compared = _compare_point_anomalies(
            (ids, vectors * _ACC),
            (ids, normal * _ACC),
            None,
            ids=ids,
            potential=(ids, potential.nominal),
            radial_derivative=(ids, -inward.nominal),
            radius=(ids, radius.nominal),
        )
        spherical_disturbance = Quantity.from_responses(
            compared.spherical_disturbance, inward.responses
        )
        spherical_anomaly = Quantity.from_responses(
            compared.spherical_anomaly, measured_anomaly.to(_ACC).responses
        )

        def gravity_rows(value, flags):
            return ObservationVector(ids, value.to(unit), flags)

        return cls(
            sites,
            effective,
            reference,
            gravity_rows(actual - gamma, zeta.mask),
            gravity_rows(actual - gamma_q, zeta.mask),
            gravity_rows(spherical_disturbance, surface.total.mask),
            gravity_rows(spherical_anomaly, surface.total.mask),
            zeta,
            ObservationVector(ids, shifted.to(u.m), zeta.mask),
        )
