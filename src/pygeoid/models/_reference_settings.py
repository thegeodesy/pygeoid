"""Resolve normal-reference metadata without evaluating the normal field."""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.conventions import tide_system
from thegeodesy.gravity import GRS80, WGS84, LevelEllipsoid
from thegeodesy.metrology import magnitude_in
from thegeodesy.referencing import Epoch

from ._model import _constant, _label
from ._model_pair import _ComparisonSpecification, _specified_pair
from ._profile import GravityProfile


@dataclass(frozen=True, slots=True, init=False)
class GravityReference:
    """Explicit normal reference settings, without changing a gravity model.

    Parameters
    ----------
    field : thegeodesy.gravity.LevelEllipsoid
        Normal surface, gravitational parameter and angular rate.
    radius : pint.Quantity
        Harmonic expansion radius in length units, not the ellipsoid axis.
    u0 : pint.Quantity
        Declared reference potential in squared metres per squared second.
    epoch : thegeodesy.referencing.Epoch
        Scalar epoch to which the declaration applies.
    tide_system : str
        Permanent tide convention declared by the caller.
    datum, provenance : str
        Explicit datum and source/edition identifiers.

    Notes
    -----
    The normal-field GM need not equal the coefficient model's GM.
    Declaring a potential or tide convention does not convert a field,
    realise a datum or certify compatibility with an external service.

    Examples
    --------
    >>> from pygeoid.models import GravityReference
    >>> from thegeodesy import u
    >>> from thegeodesy.referencing import Epoch
    >>> r = GravityReference.named(
    ...     "GRS80", radius=6371*u.km, epoch=Epoch(2451545, scale="tt"),
    ...     tide_system="tide-free", datum="caller declaration")
    >>> float(r.radius.m_as(u.km))
    6371.0
    >>> round(float(r.u0.m_as(u.m**2/u.s**2)), 2)
    62636860.85
    """

    field: LevelEllipsoid
    _radius: float
    _u0: float
    epoch: Epoch
    tide_system: str
    datum: str
    provenance: str

    def __init__(self, field, *, radius, u0, epoch, tide_system, datum, provenance):
        if not isinstance(field, LevelEllipsoid):
            raise TypeError("Expected a normal LevelEllipsoid")
        if not isinstance(epoch, Epoch) or epoch.shape != ():
            raise ValueError("Expected a scalar coordinate epoch")
        for label in (datum, provenance):
            _label(label)
        convention = _tide_label(tide_system)
        object.__setattr__(self, "field", field)
        object.__setattr__(self, "_radius", _constant(radius, u.m).magnitude)
        object.__setattr__(self, "_u0", _constant(u0, u.m**2 / u.s**2).magnitude)
        object.__setattr__(self, "epoch", epoch)
        object.__setattr__(self, "tide_system", convention)
        object.__setattr__(self, "datum", datum)
        object.__setattr__(self, "provenance", provenance)

    @property
    def gm(self):
        """Normal gravitational parameter in cubic metres per squared second."""
        return self.field.gm

    @property
    def ellipsoid(self):
        """Geometric normal surface."""
        return self.field.surface

    @property
    def omega(self):
        """Normal rotation about the minor axis in radians per second."""
        return self.field.omega

    @property
    def radius(self):
        """Declared harmonic expansion radius in metres."""
        return self._radius * u.m

    @property
    def u0(self):
        """Declared reference potential in squared metres per squared second."""
        return self._u0 * u.m**2 / u.s**2

    @classmethod
    def named(cls, name, *, radius, epoch, tide_system, datum):
        """Use released GRS80 or WGS84 normal-field constants.

        Parameters
        ----------
        name : {'GRS80', 'WGS84'}
            GRS80 [#grs80]_ or WGS84 [#wgs84]_.
        radius : pint.Quantity
            Expansion radius in length units.
        epoch : thegeodesy.referencing.Epoch
            Scalar epoch for the declaration.
        tide_system : str
            Permanent tide convention for the declaration.
        datum : str
            Datum identifier supplied by the caller.

        Returns
        -------
        GravityReference
            Reference with U0 from the selected level ellipsoid.

        Raises
        ------
        ValueError
            For an unsupported name, an invalid radius or an incompatible
            declaration.

        References
        ----------
        .. [#grs80] Moritz, H. (2000). Geodetic Reference System 1980.
           Journal of Geodesy 74, 128–133. https://doi.org/10.1007/s001900050278
        .. [#wgs84] National Geospatial-Intelligence Agency. Department of Defense
           World Geodetic System 1984, NGA.STND.0036_1.0.0_WGS84.
           Defining parameters at https://earth-info.nga.mil/?action=wgs84&dir=wgs84
        """
        systems = {
            "GRS80": (GRS80, "Moritz (2000), doi:10.1007/s001900050278"),
            "WGS84": (WGS84, "NGA.STND.0036_1.0.0_WGS84"),
        }
        if not isinstance(name, str) or name not in systems:
            raise ValueError("Unresolved normal reference system")
        field, provenance = systems[name]
        return cls(
            field,
            radius=radius,
            u0=field.surface_potential,
            epoch=epoch,
            tide_system=tide_system,
            datum=datum,
            provenance=provenance,
        )


def _tide_label(label):
    convention = tide_system(label)
    if convention not in {"mean-tide", "zero-tide", "tide-free"}:
        raise ValueError("Expected a known permanent tide convention")
    return convention


class _ResolvedReference(NamedTuple):
    comparison: _ComparisonSpecification
    ellipsoid: object
    omega: u.Quantity
    u0: u.Quantity
    datum: str
    provenance: str


def _reference_settings(
    profile,
    spec,
    *,
    expected_datum,
    ellipsoid=None,
    omega=None,
    u0=None,
    datum=None,
    provenance=None,
    reference=None,
):
    """Require an explicit matching normal surface and reference datum."""
    if reference is not None:
        if (
            not isinstance(reference, GravityReference)
            or not isinstance(profile, GravityProfile)
            or not isinstance(spec, _ComparisonSpecification)
            or any(x is not None for x in (ellipsoid, omega, u0, datum, provenance))
            or reference.radius != spec.radius
            or reference.tide_system != spec.tide_system
            or any(e != reference.epoch for e in profile.sites.epochs)
            or (profile.omega is None and reference.omega.magnitude != 0)
        ):
            raise ValueError("Conflicting explicit reference settings")
        ellipsoid, omega, u0 = reference.ellipsoid, reference.omega, reference.u0
        datum, provenance = reference.datum, reference.provenance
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
