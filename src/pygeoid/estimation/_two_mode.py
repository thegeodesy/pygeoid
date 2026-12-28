"""A small static residual field with a monopole and a degree-two zonal term."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.fields import FieldSites
from thegeodesy.gravity import RadialGravity
from thegeodesy.metrology import Quantity, magnitude_in, propagate

from pygeoid.models import GravityObservations


def _basis(sites, radius_m):
    r = sites.radii
    z = sites.xyz[np.arange(2, 3 * len(sites.ids), 3)]
    s = z / r
    p = (3 * s * s - 1) / 2
    q = Quantity.exact(radius_m * u.m) / r
    return q, p


def _background(data, background):
    if not isinstance(background, ObservationVector):
        if isinstance(background, u.Quantity):
            background = Quantity.exact(background)
        if not isinstance(background, Quantity) or background.nominal.shape:
            raise ValueError("Supply a scalar acceleration or labelled field vector")
        background = ObservationVector(
            data.sites.ids, background.to(u.uGal) * np.ones(len(data.sites.ids))
        )
    else:
        background = ObservationVector(
            background.ids, background.values.to(u.uGal), background.mask
        )
    return data.operator.apply(background).values


def _whitening(values):
    if values.uncertainty.missing:
        raise ValueError("Unresolved gravity uncertainty")
    cov = values.covariance(values).m_as(u.uGal**2)
    std = np.sqrt(np.diag(cov))
    if not np.isfinite(cov).all() or np.any(std <= 0):
        raise ValueError("Expected positive definite gravity covariance")
    corr = cov / std[:, None] / std
    eig = np.linalg.eigvalsh(corr)
    if eig[0] <= np.finfo(float).eps * len(std) * eig[-1]:
        raise ValueError("Singular gravity covariance")
    return std[:, None] * np.linalg.cholesky(corr)


def _decompose(design, scales):
    if np.any(scales <= 0) or not np.isfinite(scales).all():
        raise ValueError("Degenerate gravity design")
    left, singular, right = np.linalg.svd(design / scales, full_matrices=False)
    cutoff = 32 * np.finfo(float).eps * max(design.shape) * max(1.0, singular[0])
    if len(singular) != 2 or singular[-1] <= cutoff:
        raise ValueError("Gravity design has insufficient rank for two modes")
    return left, singular, right


def _solve(design, envelope, lower, y):
    # Test geometric rank before whitening. Otherwise, correlated weights
    # can amplify a one-ulp radius difference into an apparent datum.
    _decompose(design, np.linalg.norm(envelope, axis=0))
    white = solve_triangular(lower, design, lower=True)
    scales = np.linalg.norm(white, axis=0)
    left, singular, right = _decompose(white, scales)
    inverse = ((right.T / singular) @ left.T) / scales[:, None]
    gain = solve_triangular(lower.T, inverse.T, lower=False).T
    beta = gain @ y
    residual = y - design @ beta
    whitened = solve_triangular(lower, residual, lower=True)
    weighted = solve_triangular(lower.T, whitened, lower=False)
    return beta, gain, inverse @ inverse.T, weighted, float(whitened @ whitened)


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
        and fixed weights. There are n - 2 residual degrees of freedom.
        The covariance is supplied, with no residual rescaling.
    """

    data: GravityObservations
    radius_m: float
    coefficients: Quantity
    residuals: ObservationVector
    chi_square: float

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
        reference = next(iter(self.data.sites.points.values())).position
        if (
            not isinstance(sites, FieldSites)
            or sites.frame != reference.frame
            or next(iter(sites.points.values())).position.ellipsoid
            != reference.ellipsoid
        ):
            raise ValueError("Use the survey frame and reference ellipsoid")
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


def fit_two_mode_gravity(data, *, body, radius, background):
    """Fit two static gravitational modes to correlated radial observations.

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

    Returns
    -------
    TwoModeFit
        Fitted amplitudes, residuals and predictions with shared sources.

    Raises
    ------
    ValueError
        For missing or non-radial declarations, incompatible inputs,
        incomplete gravity uncertainties, singular residual input
        covariance or insufficient rank. Differences at a common radius
        cannot determine the monopole.

    Notes
    -----
    For position x at geocentric radius r and acceleration vector g,
    the inward component is −(x/r) · g. A transverse acceleration
    contributes to the magnitude but has zero radial projection.
    With q = R/r and p = (3(z/r)² - 1)/2, the two sample columns
    are q² and q⁴p. Apply the observation operator
    to both columns and the background. Fit by Cholesky whitening and
    singular value decomposition using the full covariance of observed
    minus background gravity at the supplied coordinates.

    Propagate signed first-order responses of gravity and position at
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
    """
    if not isinstance(data, GravityObservations) or data.sites.body != body:
        raise ValueError("Expected observations on the specified body")
    if data.observable != "inward-radial-gravity":
        raise ValueError(
            "Supply inward radial gravity with observable='inward-radial-gravity'"
        )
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
    y = data.observations.values - _background(data, background)
    lower = _whitening(y)

    q, p = _basis(data.sites, radius_m)
    q2 = q * q
    q4 = q2 * q2
    columns = [
        data.operator.apply(ObservationVector(data.sites.ids, term)).values
        for term in (q2, q4 * p)
    ]
    design = np.column_stack([col.nominal.magnitude for col in columns])
    scales = abs(data.operator.matrix) @ np.column_stack(
        [q2.nominal.magnitude, q4.nominal.magnitude]
    )
    beta, gain, inverse, weighted, cost = _solve(
        design, scales, lower, y.nominal.magnitude
    )

    # Differentiate XᵀW(y-Xβ)=0 at the fitted solution. For each design
    # column j the residual term also contributes when the fit is inexact.
    paths = [(y, gain)]
    for j, column in enumerate(columns):
        change = np.outer(inverse[:, j], weighted) - beta[j] * gain
        paths.append((column, change))
    coefficients = propagate(beta * u.uGal, *paths)
    residuals = y - (columns[0] * coefficients[0] + columns[1] * coefficients[1])
    return TwoModeFit(
        data,
        radius_m,
        coefficients,
        ObservationVector(data.observations.ids, residuals),
        cost,
    )
