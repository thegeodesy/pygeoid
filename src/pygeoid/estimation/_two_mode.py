"""A small static residual field with a monopole and a degree-two zonal term."""

from collections.abc import Mapping, Set
from dataclasses import dataclass
from itertools import chain
from numbers import Integral
from types import MappingProxyType

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import KDTree
from thegeodesy import analysis, u
from thegeodesy.data import ObservationVector
from thegeodesy.fields import FieldSites
from thegeodesy.gravity import RadialGravity, harmonic_observables
from thegeodesy.metrology import Quantity, Source, magnitude_in, propagate
from thegeodesy.numerics import Harmonics

from pygeoid.models import GravityObservations, PotentialObservations

# Fully normalised P₂₀ is √5 P₂. The 1/3 cancels the factor of three
# from differentiating the degree-two potential radially.
_MODES = (
    Harmonics([1], [0]),
    Harmonics([0, 0, 0, 1 / (3 * np.sqrt(5)), 0, 0], np.zeros(6)),
)


def _meridian(xyz):
    """Rotate zonal inputs to longitude zero, preserving signed displacements."""
    x, y, z = xyz.nominal.m_as(u.m).reshape(-1, 3).T
    h = np.hypot(x, y)
    points = np.column_stack((h, np.zeros_like(h), z))

    # Form x dx + y dy before division by h. A purely azimuthal error
    # then cancels before harmonic synthesis, even for an unknown source.
    # At a pole both zonal observables have zero horizontal derivative.
    cols = np.arange(points.size)
    rows = cols.copy()
    rows[1::3] -= 1
    weights = np.column_stack((x, y, np.ones_like(h)))
    project = csr_matrix((weights.ravel(), (rows, cols)), shape=(cols.size, cols.size))
    scale = np.ones(points.size)
    np.divide(1, h, out=scale[::3], where=h != 0)
    responses = {
        source: (project @ effect).multiply(scale[:, None])
        for source, effect in xyz.responses.items()
    }
    return Quantity.from_responses(points.ravel() * u.m, responses)


def _basis(xyz, radius_m, fields):
    """Return dimensionless mode responses for T/R and inward acceleration."""
    radius = radius_m * u.m
    acceleration = 1 * u.m / u.s**2
    gm = acceleration * radius**2
    xyz = _meridian(xyz)
    modes = [
        harmonic_observables(mode, xyz, gm=gm, reference_radius=radius, fields=fields)
        for mode in _MODES
    ]

    terms = {}
    if "potential" in fields:
        scale = acceleration * radius
        terms["potential"] = tuple(mode.potential / scale for mode in modes)
    if "inward" in fields:
        terms["inward"] = tuple(mode.inward / acceleration for mode in modes)
    return terms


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


def _check_common(data, other):
    _check_sites(data.sites, other.sites)
    if (
        data.tide_system != other.tide_system
        or data.correction_basis != other.correction_basis
    ):
        raise ValueError("Use a common tide system and correction basis")


def _check_potential(data, potential):
    if not isinstance(potential, PotentialObservations):
        raise ValueError("Supply observations of gravitational potential")
    _check_common(data, potential)
    if set(data.rows).intersection(potential.rows):
        raise ValueError("Repeated observation ID across gravity and potential")
    if _evidence(data) & _evidence(potential):
        raise ValueError("Reused parent observation across gravity and potential")


def _evidence(block):
    return set(block.rows) | {p for row in block.rows.values() for p in row.parents}


def _check_holdout(training, held_out):
    if _evidence(training) & _evidence(held_out):
        raise ValueError("Reused observation or parent in held-out data")
    marks = {s.id for s in training.sites.points.values()}
    if any(s.id in marks for s in held_out.sites.points.values()):
        raise ValueError("Reused physical site in held-out data")

    # Also catch a renamed site, allowing roundoff in conversion to Cartesian
    # coordinates (about 45 nm at Earth radius).
    xyz = training.sites.xyz.nominal.m_as(u.m).reshape(-1, 3)
    target = held_out.sites.xyz.nominal.m_as(u.m).reshape(-1, 3)
    limit = 32 * np.finfo(float).eps * np.linalg.norm(target, axis=1)
    if np.any(KDTree(xyz).query(target)[0] <= limit):
        raise ValueError("Coincident training and held-out sites")


def _huber_inputs(y, rows, groups, cutoff, sources):
    """Align group limits and signed Gaussian effects with the joint system."""
    if not isinstance(groups, Mapping) or set(groups) != set(rows):
        raise ValueError("Supply a Huber group for every observation ID")
    groups = {key: groups[key] for key in rows}
    parents = {}
    for key, row in rows.items():
        group = groups[key]
        if isinstance(group, bool) or not (
            isinstance(group, Integral)
            or (isinstance(group, str) and group and group == group.strip())
        ):
            raise ValueError("Supply an integer or a non-blank Huber group name")
        for parent in (key, *row.parents):
            if parents.setdefault(parent, group) != group:
                raise ValueError("Keep parent and related rows in one Huber group")

    names = dict.fromkeys(groups.values())
    if cutoff is None:
        if len(names) < len(groups):
            raise ValueError("Choose a cutoff for multi-row Huber groups")
        cutoff = 1.345
    elif isinstance(cutoff, Mapping):
        if set(cutoff) != names.keys():
            raise ValueError("Supply a cutoff for every Huber group")
        cutoff = [cutoff[name] for name in names]
    elif np.ndim(cutoff):
        raise ValueError("Use a scalar or group-labelled cutoffs")

    shared = None
    if sources:
        responses = y.responses
        if any(
            not isinstance(s, Source) or not s.known or s not in responses
            for s in sources
        ) or len(set(sources)) != len(sources):
            raise ValueError("Supply distinct, known sources of the reduced inputs")
        shared = np.hstack([responses[s].toarray() for s in sources])
    return MappingProxyType(groups), cutoff, shared


def _equations(data, background, radius_m):
    """Express one observation block and its two responses in gravity units."""
    y = data.observations.values - _background(data, background)
    if y.uncertainty.missing:
        raise ValueError("Unresolved gravity or potential uncertainty")

    # Bound each mode before cancellation at a P₂ node or in a tie or mean.
    xyz = data.sites.xyz
    q = radius_m / np.hypot.reduce(xyz.nominal.m_as(u.m).reshape(-1, 3), axis=1)
    q2 = q * q
    if isinstance(data, PotentialObservations):
        field = "potential"
        y = (y / (radius_m * u.m)).to(u.uGal)
        first, second = q, q2 * q / 3
    else:
        field = "inward"
        first, second = q2, q2 * q2

    terms = _basis(xyz, radius_m, (field,))[field]
    columns = [
        data.operator.apply(ObservationVector(data.sites.ids, term)).values
        for term in terms
    ]
    envelope = abs(data.operator.matrix) @ np.column_stack((first, second))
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
    chi_square : float or None
        Squared norm of the whitened residuals with nominal coordinates
        and fixed weights. For n rows across both blocks there are n − 2
        residual degrees of freedom. None for a Huber fit.
    potential : PotentialObservations or None
        Potential observations used alongside gravity, if supplied.
    potential_residuals : ObservationVector or None
        Observed minus background minus fitted potential in m²/s²,
        in the order of the potential observations, if supplied.
    huber : thegeodesy.analysis.HuberAdjustment or None
        For a Huber fit, ``groups``, ``weights`` and ``radii`` in group order,
        ``iterations`` and ``objective``. Numerical residuals here are in µGal,
        first gravity, then potential divided by the reference radius.
    huber_groups : mapping or None
        Observation ID to group label, in joint observation order.
    shared_sources : tuple of thegeodesy.metrology.Source
        Trusted Gaussian sources in the order of ``huber.source_offsets``,
        with one offset per source direction. Empty by default.
    """

    data: GravityObservations
    radius_m: float
    coefficients: Quantity
    residuals: ObservationVector
    chi_square: float | None
    potential: PotentialObservations | None = None
    potential_residuals: ObservationVector | None = None
    huber: analysis.HuberAdjustment | None = None
    huber_groups: Mapping[str, str | int] | None = None
    shared_sources: tuple[Source, ...] = ()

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
        return RadialGravity(sites, **self._predict(sites, ("potential", "inward")))

    def _predict(self, sites, fields):
        basis = _basis(sites.xyz, self.radius_m, fields)
        c, a = self.coefficients[0], self.coefficients[1]
        predictions = {}
        for field, (first, second) in basis.items():
            value = c * first + a * second
            if field == "potential":
                value = (value * (self.radius_m * u.m)).to(u.m**2 / u.s**2)
            else:
                value = value.to(u.uGal)
            predictions[field] = ObservationVector(sites.ids, value)
        return predictions

    def prediction_errors(self, held_out, *, background):
        """Compare a training fit with observations at held-out sites.

        Parameters
        ----------
        held_out : GravityObservations or PotentialObservations
            Unused observations of inward radial acceleration or gravitational
            potential on the same field and datum, with matching conventions.
        background : pint.Quantity, Quantity or ObservationVector
            Background for this observable at the held-out sites, as for
            ``fit_two_mode_gravity``.

        Returns
        -------
        ObservationVector
            Observed minus background minus predicted, in held-out row order
            in µGal or m²/s². Shared measurement, background and coordinate
            responses enter with their signs. No Huber weight is applied.

        Raises
        ------
        ValueError
            For incompatible conventions, reused observation, parent or site
            IDs, or coincident nominal coordinates to roundoff.

        Notes
        -----
        Fit anew on the training sites for each split. Exclude held-out data
        from reductions, background estimation and tuning. Use consistent
        physical IDs even if the mark has moved. Evaluation IDs are local.
        Shared sources can correlate errors across splits.
        """
        if isinstance(held_out, GravityObservations):
            if held_out.observable != "inward-radial-gravity":
                raise ValueError("Supply held-out inward radial gravity")
        elif not isinstance(held_out, PotentialObservations):
            raise ValueError("Supply held-out gravity or potential observations")
        _check_common(self.data, held_out)
        _check_holdout(self.data, held_out)
        if self.potential is not None:
            _check_holdout(self.potential, held_out)

        field = "inward" if isinstance(held_out, GravityObservations) else "potential"
        signal = self._predict(held_out.sites, (field,))[field]
        reduced = held_out.observations.values - _background(held_out, background)
        errors = reduced - held_out.operator.apply(signal).values
        return ObservationVector(held_out.observations.ids, errors)


def fit_two_mode_gravity(
    data,
    *,
    body,
    radius,
    background,
    potential=None,
    potential_background=None,
    huber_groups=None,
    cutoff=None,
    shared_sources=(),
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
    huber_groups : mapping of str to str or int, optional
        By default fit by generalised least squares. To use Huber estimation,
        map every gravity and potential observation ID to a group label.
        Group rows susceptible to the same disturbance. Keep a parent
        observation and all rows derived from it together. Each group
        receives one weight.
    cutoff : float or mapping, optional
        Positive dimensionless Huber threshold, common or keyed by group.
        The default 1.345 applies only to single readings. For multi-row
        groups specify thresholds for their dimension and noise model.
    shared_sources : sequence of thegeodesy.metrology.Source, optional
        Trusted Gaussian effects for a Huber fit. Select source identities
        from the measurements or backgrounds, e.g. ``tuple(zero.responses)``
        for a shared zero error. After removing their signed responses the
        remaining covariance must be positive definite and block diagonal
        by group. No shared effects are removed by default.

    Returns
    -------
    TwoModeFit
        Fitted amplitudes, residuals and predictions with shared sources.

    Raises
    ------
    TypeError, ValueError
        For missing or incompatible declarations, repeated evidence
        across blocks, incomplete uncertainties, singular residual input
        covariance, insufficient rank or undefined Huber sensitivity.
        Differences alone at a common radius cannot determine the monopole.
    thegeodesy.analysis.ConvergenceError
        If the Huber weights fail to stabilise.
    FloatingPointError
        If numerical overflow or underflow prevents evaluation of the
        least-squares sensitivity.

    Notes
    -----
    For position x at geocentric radius r and acceleration vector g,
    the inward component is −(x/r) · g. A transverse acceleration
    contributes to the magnitude but has zero radial projection.
    With q = R/r and p = (3(z/r)² − 1)/2, residual potential T satisfies
    T/R = c q + a q³p/3. The inward component −∂T/∂r is c q² + a q⁴p.
    Apply each observation operator to both columns and its background.
    Divide potential residual inputs and their signed error responses by
    the fixed R. Both fits use the full covariance of observed minus
    background values, including correlations between blocks.
    Check geometric rank before whitening,
    so roundoff in a common radius cannot establish a gravity datum.

    The exterior radial powers follow Barthelmes (2013), equation 125,
    doi:10.2312/GFZ.b103-0902-26. The Huber option extends the scalar
    weight in Duchnowski and Wyszkowska (2024), equation 17,
    doi:10.1088/1361-6501/ad28ec, to a group Mahalanobis distance d.
    After fitting Gaussian effects with a quadratic penalty, the group
    weight is min(1, cutoff/d), or one at zero. Scales are external.
    Low weight alone does not identify a faulty observation. One group
    with no shared effects gives the least-squares estimate.

    Propagate signed first-order responses of both observables and positions
    at fixed input covariance. The Huber derivative includes the change of
    weights, so local uncertainty requires a differentiable, identifiable
    solution. No residual rescaling or coordinate adjustment is applied.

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

    Fit on the surface, then check a new equatorial reading at twice R.

    >>> robust = fit_two_mode_gravity(data, body="Earth", radius=6371*u.km,
    ...     background=0*u.uGal, potential=potential, potential_background=0*unit,
    ...     huber_groups={"E":"equator", "N":"north", "tie":"section"})
    >>> robust.huber.weights.tolist()
    [1.0, 1.0, 1.0]
    >>> high = FieldSites({"H": site("high", [12742,0,0])})
    >>> obs = ObservationVector(["H"], Quantity([0.75]*u.uGal, uncertainty=0.1))
    >>> row = GravityRow("absolute", ("H",), (1,), ("flight",))
    >>> check = GravityObservations(high, obs, {"H":row}, "zero tide", "residual",
    ...                             observable="inward-radial-gravity")
    >>> errors = robust.prediction_errors(check, background=0*u.uGal)
    >>> errors.values.nominal.m_as(u.uGal).round(6).tolist()
    [0.25]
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
    inputs = design, y.nominal.m_as(u.uGal), y.covariance(y).m_as(u.uGal**2)
    geometry = {
        "column_scales": np.linalg.norm(envelope, axis=0),
        "rcond": 32 * np.finfo(float).eps * max(design.shape),
    }
    if isinstance(shared_sources, str | Mapping | Set):
        raise TypeError("Supply an ordered sequence of shared sources")
    sources = tuple(shared_sources)
    if huber_groups is None:
        if cutoff is not None or sources:
            raise ValueError("Supply Huber groups with cutoffs or shared sources")
        fit = analysis.adjust_linear(*inputs, **geometry)
        chi_square, huber = fit.chi_square, None
    else:
        rows = dict(data.rows)
        if potential is not None:
            rows.update(potential.rows)
        huber_groups, cutoff, shared = _huber_inputs(
            y, rows, huber_groups, cutoff, sources
        )
        fit = analysis.adjust_huber(
            *inputs,
            groups=tuple(huber_groups.values()),
            cutoff=cutoff,
            shared=shared,
            **geometry,
        )
        chi_square, huber = None, fit

    sensitivity = fit.sensitivity()
    paths = [(y, sensitivity.gain)]
    for j, column in enumerate(columns):
        paths.append((column, sensitivity.design_gain(j)))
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
        chi_square,
        potential,
        potential_residuals,
        huber,
        huber_groups,
        sources,
    )
