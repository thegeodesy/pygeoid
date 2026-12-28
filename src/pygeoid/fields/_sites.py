"""Gravitational field evaluation on ordered, dated point supports."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.geometry import Site
from thegeodesy.metrology import Quantity


@dataclass(frozen=True, slots=True, eq=False)
class FieldSites:
    """Identify ordered field evaluations by their point supports.

    Parameters
    ----------
    points : mapping of str to thegeodesy.geometry.Site
        Unique evaluation IDs in desired output order. Site names may
        repeat. Each position supplies its body, reference ellipsoid,
        frame and coordinate epoch. All positions must share the same
        frame and surface. The caller propagates motion to the requested
        epochs before evaluating the field.

    Raises
    ------
    TypeError, ValueError
        If a point, identifier or spatial reference is missing or incompatible.
    """

    points: Mapping[str, Site]

    def __post_init__(self):
        if not isinstance(self.points, Mapping) or not self.points:
            raise ValueError("Supply a nonempty mapping of evaluation IDs to sites")
        points = dict(self.points)
        for key, site in points.items():
            if not isinstance(key, str) or not key or key.strip() != key:
                raise ValueError("Expected a nonempty evaluation ID")
            if not isinstance(site, Site):
                raise TypeError("Supply a dated Site for every evaluation")
        first = next(iter(points.values())).position
        for site in points.values():
            p = site.position
            if p.frame != first.frame or p.ellipsoid != first.ellipsoid:
                raise ValueError("Incompatible body, ellipsoid or reference frame")
        object.__setattr__(self, "points", MappingProxyType(points))

    @property
    def ids(self):
        """Evaluation identifiers in output order."""
        return tuple(self.points)

    @property
    def body(self):
        """Central body named by the reference ellipsoid."""
        return next(iter(self.points.values())).position.ellipsoid.body

    @property
    def frame(self):
        """Body-fixed frame realisation."""
        return next(iter(self.points.values())).position.frame

    @property
    def epochs(self):
        """Scalar coordinate epochs, in site order with their original scales."""
        return tuple(site.position.epoch for site in self.points.values())

    @property
    def radii(self):
        """Geocentric radii in metres, retaining shared coordinate uncertainty."""
        radii = []
        for site in self.points.values():
            xyz = site.position.xyz
            x, y, z = xyz.nominal.magnitude
            if x == y == 0:
                # Longitude is singular, but dr/dz is +/-1 on the axis
                # and horizontal errors have zero first-order response.
                radius = xyz[2] if z > 0 else -xyz[2]
            else:
                radius = site.position.spherical.radius
            radii.append(radius)
        return Quantity.stack(radii)


@dataclass(frozen=True, slots=True, eq=False)
class FieldEvaluation:
    """Gravitational potential and inward radial acceleration at the same sites.

    Parameters
    ----------
    sites : FieldSites
        Locations and coordinate epochs in evaluation order.
    potential, downward : ObservationVector
        Gravitational potential in units of length squared per time squared
        and downward radial acceleration in units of length per time squared.
        Rows must have identical IDs, order and masks. Use the values'
        covariance method for joint uncertainty including common sources.
    """

    sites: FieldSites
    potential: ObservationVector
    downward: ObservationVector

    def __post_init__(self):
        if not isinstance(self.sites, FieldSites):
            raise TypeError("Expected FieldSites")
        for vector, unit in (
            (self.potential, u.m**2 / u.s**2),
            (self.downward, u.m / u.s**2),
        ):
            if (
                not isinstance(vector, ObservationVector)
                or vector.ids != self.sites.ids
            ):
                raise ValueError("Field rows must match the requested site order")
            vector.values.to(unit)
        if self.potential.mask != self.downward.mask:
            raise ValueError("Mismatched field masks")


def evaluate_monopole(sites, gm, *, body):
    """Evaluate the static monopole of a gravitational field at paired sites.

    Parameters
    ----------
    sites : FieldSites
        Dated point supports in a common body-fixed reference frame.
    gm : Quantity or pint.Quantity
        Positive scalar gravitational parameter, convertible to m³/s².
        A Pint value is exact. The same parameter applies at all epochs.
    body : str
        Body for which the parameter was supplied. Must match the sites.

    Returns
    -------
    FieldEvaluation
        Ordered gravitational potential V = GM/r in m²/s² and downward
        acceleration -dV/dr = GM/r² in m/s². Both use geocentric radius
        and retain first-order responses to GM and position. Rotation,
        higher degrees and time-dependent effects are excluded.

    Raises
    ------
    TypeError, ValueError
        For incompatible locations, units or a nonpositive parameter.

    Examples
    --------
    >>> from pygeoid import u
    >>> from pygeoid.fields import FieldSites, evaluate_monopole
    >>> from thegeodesy.geometry import Ellipsoid, Position, Site
    >>> from thegeodesy.referencing import Epoch
    >>> ell = Ellipsoid("sphere", "test", 6000*u.km, 0)
    >>> p = Position([6000, 0, 0]*u.km, ell, "F", Epoch(2451545, scale="tt"))
    >>> sites = FieldSites({"visit": Site("pier", p)})
    >>> field = evaluate_monopole(sites, 3.6e14*u.m**3/u.s**2, body="test")
    >>> field.downward.values.nominal.m_as(u.m/u.s**2).tolist()
    [10.0]
    """
    if not isinstance(sites, FieldSites) or body != sites.body:
        raise ValueError("Sites and model must identify the same body")
    if isinstance(gm, u.Quantity):
        gm = Quantity.exact(gm)
    if not isinstance(gm, Quantity):
        raise TypeError("Supply a gravitational parameter with units")
    gm = gm.to(u.m**3 / u.s**2)
    if gm.nominal.shape or gm.nominal.magnitude <= 0:
        raise ValueError("Expected a positive scalar gravitational parameter")
    radius = sites.radii
    potential = gm / radius
    return FieldEvaluation(
        sites,
        ObservationVector(sites.ids, potential),
        ObservationVector(sites.ids, potential / radius),
    )
