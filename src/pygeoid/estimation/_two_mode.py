"""A small static residual field with a monopole and a degree-two zonal term."""

from dataclasses import dataclass
from itertools import chain

import numpy as np
from thegeodesy import analysis, u
from thegeodesy.data import ObservationVector
from thegeodesy.fields import FieldSites
from thegeodesy.gravity import RadialGravity
from thegeodesy.metrology import Quantity, magnitude_in, propagate

from pygeoid.models import GravityObservations, PotentialObservations


def _basis(sites, radius_m):
    r = sites.radii
    z = sites.xyz[np.arange(2, 3 * len(sites.ids), 3)]
    s = z / r
    p = (3 * s * s - 1) / 2
    q = Quantity.exact(radius_m * u.m) / r
    return q, p


def _background(data, background):
    unit = data.observations.values.nominal.units
    if not isinstance(background, ObservationVector):
        if isinstance(background, u.Quantity):
            background = Quantity.exact(background)
        if not isinstance(background, Quantity) or background.nominal.shape:
            raise ValueError("Supply a scalar background or labelled field vector")
        background = ObservationVector(
            data.sites.ids, background.to(unit) * np.ones(len(data.sites.ids))
        )
    else:
        background = ObservationVector(
            background.ids, background.values.to(unit), background.mask
        )
    return data.operator.apply(background).values


def _check_sites(reference, sites):
    first = next(iter(reference.points.values())).position
    if (
        not isinstance(sites, FieldSites)
        or sites.frame != first.frame
        or next(iter(sites.points.values())).position.ellipsoid != first.ellipsoid
    ):
        raise ValueError("Use the survey frame and reference ellipsoid")


def _check_potential(data, potential):
    if not isinstance(potential, PotentialObservations):
        raise ValueError("Supply observations of gravitational potential")
    _check_sites(data.sites, potential.sites)
    if (
        data.tide_system != potential.tide_system
        or data.correction_basis != potential.correction_basis
    ):
        raise ValueError("Use a common tide system and correction basis")
    if set(data.rows).intersection(potential.rows):
        raise ValueError("Repeated observation ID across gravity and potential")
    parents = {key for row in data.rows.values() for key in row.parents}
    if any(parents.intersection(row.parents) for row in potential.rows.values()):
        raise ValueError("Reused parent observation across gravity and potential")


def _equations(data, background, radius_m):
    """Express one observation block and its two responses in gravity units."""
    y = data.observations.values - _background(data, background)
    if y.uncertainty.missing:
        raise ValueError("Unresolved gravity or potential uncertainty")

    q, p = _basis(data.sites, radius_m)
    q2 = q * q
    if isinstance(data, PotentialObservations):
        y = (y / (radius_m * u.m)).to(u.uGal)
        first, second = q, q2 * q / 3
    else:
        first, second = q2, q2 * q2
    columns = [
        data.operator.apply(ObservationVector(data.sites.ids, term)).values
        for term in (first, second * p)
    ]
    # Use unsigned radial envelopes before cancellation by ties or means.
    envelope = abs(data.operator.matrix) @ np.column_stack(
        [first.nominal.magnitude, second.nominal.magnitude]
    )
    return y, columns, envelope


@dataclass(frozen=True, slots=True, eq=False)
class TwoModeFit:
    """Static residual coefficients and their signed sensitivity to the survey.

    Attributes
    ----------
    data : GravityObservations
        Original observations, physical samples and conventions.
    radius_m : float
        Exact reference radius in metres.
    coefficients : thegeodesy.metrology.Quantity
        Monopole and degree-two zonal gravity amplitudes (c, a) in µGal,
        shape (2,). The degree-two polynomial is unnormalised.
    residuals : ObservationVector
        Observed minus background minus fitted gravity, in µGal and in
        observation order.
    chi_square : float
        Squared norm of the whitened residuals with nominal coordinates
        and fixed weights. For n rows across both blocks there are n − 2
        residual degrees of freedom. No residual rescaling is applied.
    potential : PotentialObservations or None
        Potential observations used alongside gravity, if supplied.
    potential_residuals : ObservationVector or None
        Observed minus background minus fitted potential in m²/s²,
        in the order of the potential observations, if supplied.
    """

    data: GravityObservations
    radius_m: float
    coefficients: Quantity
    residuals: ObservationVector
    chi_square: float
    potential: PotentialObservations | None = None
    potential_residuals: ObservationVector | None = None

    def predict(self, sites):
        """Predict the residual potential and downward radial acceleration.

        Parameters
        ----------
        sites : thegeodesy.fields.FieldSites
            Ordered evaluation points in the survey frame on the same body.
            Coordinate epochs are retained. The model is time independent.

        Returns
        -------
        thegeodesy.gravity.RadialGravity
            Residual potential in m²/s² and inward acceleration in µGal.
            Both retain the fitted sources and target position effects.
            Use ``potential.values.covariance(inward.values)`` on the
            returned vectors for their cross-covariance.

        Raises
        ------
        ValueError
            For a different frame or reference ellipsoid.

        Notes
        -----
        With q = R/r and p = (3(z/r)² - 1)/2, the potential is
        T = R(cq + a q³p/3) in SI units. The inward acceleration is
        -∂T/∂r = c q² + a q⁴p. The potential vanishes at infinity.
        The supplied background and rotation are excluded.
        """
        _check_sites(self.data.sites, sites)
        q, p = _basis(sites, self.radius_m)
        c, a = self.coefficients[0], self.coefficients[1]
        q2 = q * q
        g = c * q2 + a * q2 * q2 * p
        potential = ((c * q + a * q * q2 * p / 3) * (self.radius_m * u.m)).to(
            u.m**2 / u.s**2
        )
        return RadialGravity(
            sites,
            ObservationVector(sites.ids, potential),
            ObservationVector(sites.ids, g.to(u.uGal)),
        )


def fit_two_mode_gravity(
    data, *, body, radius, background, potential=None, potential_background=None
):
    """Fit two static modes to inward radial gravity and optional potential.

    Parameters
    ----------
    data : GravityObservations
        Absolute values, end-minus-start differences or fixed means. Supply
        inward radial gravity on one body, reduced to a common static field.
        Declare ``observable='inward-radial-gravity'`` even for residuals.
        Reduce measurements to this component before constructing the
        rows. A gravity magnitude alone cannot determine the component.
    body : str
        Expected body of the survey coordinates.
    radius : pint.Quantity
        Exact positive scalar reference radius R, with length units.
    background : pint.Quantity, thegeodesy.metrology.Quantity or ObservationVector
        Inward radial acceleration at the samples. Supply a scalar
        shared by all sites, or an unmasked vector in site order. Include
        the same tide and rotation conventions as the observations. A
        plain scalar with units is exact. Use an explicit zero for residuals.
    potential : PotentialObservations, optional
        Absolute, end-minus-start or weighted gravitational potential
        observations on the same static field. Supply
        the same reference ellipsoid, frame, tide system and correction
        basis as for gravity. Site labels are local to each block.
        Use distinct observation and parent IDs across blocks. Preserve
        common calibration or other shared errors as the same sources.
    potential_background : pint.Quantity, Quantity or ObservationVector, optional
        Required with ``potential`` only. Gravitational potential in m²/s²
        or equivalent, as a scalar or an unmasked vector in potential
        site order. Use an explicit zero for residual observations.
        Align the potential datum first. No free offset is estimated.

    Returns
    -------
    TwoModeFit
        Fitted amplitudes, residuals and predictions with shared sources.

    Raises
    ------
    ValueError
        For missing or incompatible declarations, repeated evidence
        across blocks, incomplete uncertainties, singular residual input
        covariance or insufficient rank. Differences alone at a common
        radius cannot determine the monopole.

    Notes
    -----
    For position x at geocentric radius r and acceleration vector g,
    the inward component is −(x/r) · g. A transverse acceleration
    contributes to the magnitude but has zero radial projection.
    With q = R/r and p = (3(z/r)² − 1)/2, residual potential T satisfies
    T/R = c q + a q³p/3. The inward component −∂T/∂r is c q² + a q⁴p.
    Apply each observation operator to both columns and its background.
    Divide potential residual inputs and their signed error responses by
    the fixed R. Use ``thegeodesy.analysis.adjust_linear`` with the full
    covariance of observed minus background values, including correlations
    between blocks. Check geometric rank before whitening,
    so roundoff in a common radius cannot establish a gravity datum.

    Propagate signed first-order responses of both observables and position at
    fixed weights. The fit does not adjust the station coordinates or
    estimate an error model. The exterior radial powers follow Barthelmes
    (2013), equation 125, doi:10.2312/GFZ.b103-0902-26.

    Examples
    --------
    >>> from thegeodesy.fields import FieldSites
    >>> from pygeoid.models import GravityObservations, GravityRow
    >>> from pygeoid.estimation import fit_two_mode_gravity
    >>> from thegeodesy import u
    >>> from thegeodesy.geometry import Ellipsoid, Position, Site
    >>> from thegeodesy.referencing import Epoch
    >>> from thegeodesy.metrology import Quantity
    >>> from thegeodesy.data import ObservationVector
    >>> earth = Ellipsoid("sphere", "Earth", 6371*u.km, 0)
    >>> t = Epoch.from_iso("2025-01-01", scale="utc")
    >>> def site(key, xyz):
    ...     return Site(key, Position(xyz*u.km, earth, "F", t))
    >>> sites = FieldSites({"E":site("E",[6371,0,0]), "N":site("N",[0,0,6371])})
    >>> values = ObservationVector(sites.ids, Quantity([-4,20]*u.uGal, uncertainty=1))
    >>> rows = {k:GravityRow("absolute",(k,),(1,),(k,)) for k in sites.ids}
    >>> data = GravityObservations(sites, values, rows, "zero tide", "residual",
    ...                            observable="inward-radial-gravity")
    >>> fit = fit_two_mode_gravity(data, body="Earth", radius=6371*u.km,
    ...                            background=0*u.uGal)
    >>> fit.coefficients.nominal.m_as(u.uGal).round(6).tolist()
    [4.0, 16.0]
    >>> from pygeoid.models import PotentialObservations
    >>> unit = u.m**2 / u.s**2
    >>> values = ObservationVector(["tie"], Quantity([0.50968]*unit, uncertainty=0.01))
    >>> tie = GravityRow("difference", ("E","N"), (-1,1), ("section",))
    >>> potential = PotentialObservations(sites, values, {"tie":tie},
    ...                                   "zero tide", "residual")
    >>> joint = fit_two_mode_gravity(data, body="Earth", radius=6371*u.km,
    ...     background=0*u.uGal, potential=potential, potential_background=0*unit)
    >>> bool(abs(joint.potential_residuals.values.nominal.m_as(unit)[0]) < 1e-12)
    True
    """
    if (
        not isinstance(data, GravityObservations)
        or data.observable != "inward-radial-gravity"
    ):
        raise ValueError(
            "Supply inward radial gravity with observable='inward-radial-gravity'"
        )
    if data.sites.body != body:
        raise ValueError("Expected observations on the specified body")
    if (potential is None) != (potential_background is None):
        raise ValueError("Supply potential and its background together")
    if potential is not None:
        _check_potential(data, potential)

    length = magnitude_in(radius, u.m)
    if (
        np.ndim(length)
        or np.ma.is_masked(length)
        or np.iscomplexobj(length)
        or length <= 0
        or not np.isfinite(length)
    ):
        raise ValueError("Expected a positive scalar reference radius")
    radius_m = float(length)

    y, columns, envelope = _equations(data, background, radius_m)
    if potential is not None:
        values, terms, bounds = _equations(potential, potential_background, radius_m)
        y = Quantity.stack(chain(y, values))
        columns = [
            Quantity.stack(chain(g, v)) for g, v in zip(columns, terms, strict=True)
        ]
        envelope = np.vstack((envelope, bounds))

    design = np.column_stack([col.nominal.magnitude for col in columns])
    fit = analysis.adjust_linear(
        design,
        y.nominal.m_as(u.uGal),
        y.covariance(y).m_as(u.uGal**2),
        column_scales=np.linalg.norm(envelope, axis=0),
        rcond=32 * np.finfo(float).eps * max(design.shape),
    )

    # Differentiate XᵀW(y-Xβ)=0 at the fitted solution. For each design
    # column j the residual term also contributes when the fit is inexact.
    paths = [(y, fit.gain)]
    for j, column in enumerate(columns):
        change = np.outer(fit.covariance[:, j], fit.weighted_residuals)
        paths.append((column, change - fit.parameters[j] * fit.gain))
    coefficients = propagate(fit.parameters * u.uGal, *paths)

    residuals = y - (columns[0] * coefficients[0] + columns[1] * coefficients[1])
    potential_residuals = None
    if potential is not None:
        n = len(data.observations.ids)
        potential_residuals = ObservationVector(
            potential.observations.ids,
            (residuals[n:] * (radius_m * u.m)).to(u.m**2 / u.s**2),
        )
        residuals = residuals[:n]
    return TwoModeFit(
        data,
        radius_m,
        coefficients,
        ObservationVector(data.observations.ids, residuals),
        fit.chi_square,
        potential,
        potential_residuals,
    )
