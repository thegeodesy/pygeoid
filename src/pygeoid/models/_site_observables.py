"""Local observables at the same labelled, explicitly chosen sites."""

from collections.abc import Mapping
from types import MappingProxyType
from typing import NamedTuple

from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.fields import FieldSites, VectorSamples
from thegeodesy.metrology import Quantity

from ._local_acceleration import _project_acceleration
from ._model import GravityModel
from ._site_deflection import _site_deflection
from ._site_field import _site_field
from ._site_potential import _coordinates, _gravity_potential, _norm, _normal_gravity


def _site_observables(
    model,
    sites,
    *,
    omega,
    tide_system,
    mask,
    pole_longitudes,
    block_size=64,
    measured=False,
):
    """Return gravitational potential and gravitational/centrifugal/total NED."""
    sample, missing = _site_field(
        model, sites, tide_system=tide_system, mask=mask, block_size=block_size
    )
    rows = _project_acceleration(
        sample,
        missing,
        sites,
        omega=0 * u.rad / u.s if omega is None else omega,
        body=model.body,
        pole_longitudes=pole_longitudes,
        measured=measured,
    )
    return sample.field.samples.rows, rows, missing


class _SiteEvaluation(NamedTuple):
    model: GravityModel
    sites: FieldSites
    gravitational_potential: ObservationVector
    gravitational_acceleration: VectorSamples
    centrifugal_acceleration: VectorSamples
    total_acceleration: VectorSamples
    omega: u.Quantity | Quantity | None
    pole_longitudes: Mapping[str, u.Quantity]

    @property
    def ids(self):
        return self.gravitational_potential.ids

    @property
    def mask(self):
        return self.gravitational_potential.mask

    def gravity_potential(self):
        """Return gravitational plus centrifugal potential.

        Returns
        -------
        thegeodesy.data.ObservationVector
            Total potential in m²/s², retaining the input IDs, mask and
            signed responses. With no spin this equals gravitational
            potential. No datum offset is added.
        """
        return _gravity_potential(self)

    def gravitation(self):
        """Return the labelled norm of gravitation alone in m/s².

        The gravitational north, east and down components are already
        available as gravitational_acceleration. The magnitude is not
        the signed downward component.
        """
        return _norm(self.gravitational_acceleration)

    def gravity(self):
        """Return the labelled norm of total gravity in m/s².

        Combine the gravitational and centrifugal vectors before taking
        their norm. Retain the common source responses and mask.
        """
        return _norm(self.total_acceleration)

    def ellipsoidal_height(self, *, at_zero=False):
        """Return the labelled effective evaluation heights in metres.

        Parameters
        ----------
        at_zero : bool, default False
            False retains the actual ellipsoidal height. True identifies
            the surface at the same geodetic latitude and longitude,
            not a physical observation height or elevation above a geoid.
        """
        _, height = _coordinates(self, at_zero)
        return ObservationVector(self.ids, height, self.mask)

    def normal_gravity(self, *, reference, at_zero=False):
        """Evaluate the closed normal gravity magnitude.

        Parameters
        ----------
        reference : thegeodesy.gravity.LevelEllipsoid or GravityReference
            Explicit normal field including its own GM and rotation.
            The sites must use its ellipsoid and body-fixed polar axis.
            For GravityReference also require matching epoch and tide
            convention; no conversion is performed.
        at_zero : bool, default False
            Evaluate at actual ellipsoidal heights or at zero height
            along the same geodetic normals. No orthometric-height
            substitution or observed-field continuation is performed.

        Returns
        -------
        thegeodesy.data.ObservationVector
            Normal acceleration magnitude in m/s² with the original IDs
            and mask. Signed coordinate responses are retained.
        """
        return _normal_gravity(self, reference, at_zero)

    def deflection(self, *, normal_acceleration, angular_unit=u.rad):
        """Compare finite upward verticals at the original evaluation heights.

        Parameters
        ----------
        normal_acceleration : thegeodesy.fields.VectorSamples
            Explicit independently evaluated normal acceleration, in the
            body-fixed Cartesian axes of the very same FieldSites, with
            matching masks. The caller is responsible for the physical
            normal reference, epoch, permanent tide convention and spin.
            A normal magnitude at the ellipsoid is not sufficient.
        angular_unit : pint.Unit, default u.rad
            Radians or arcseconds.

        Returns
        -------
        tuple
            One row per evaluation ID, including the NED frame and input
            mask. Angle, north and east contain nominal unsigned separation
            and signed projected angular differences, with their measured
            first-order responses when differentiable. Positive directions
            turn the reference upward vertical north or east. A null vector
            or undefined projection gives None, not zero; a defined angle
            with undefined uncertainty differential has measured=None.
            The separate linear field retains the existing nominal plumb
            ratios relative to the ellipsoidal normal, not a finite
            difference between two gravity vectors.

        Notes
        -----
        The geodetic local meridian (explicit at a pole) defines the
        projection planes. No height continuation, service-specific sign
        adjustment or implied normal vector is introduced. The finite
        common-frame operation requires thegeodesy 0.0.22 or later.
        """
        return _site_deflection(self, normal_acceleration, angular_unit)


def _evaluate_sites(
    model, sites, *, omega, tide_system, mask, pole_longitudes, block_size
):
    """Wrap the existing observables in labelled field components."""
    if not isinstance(sites, FieldSites):
        raise TypeError("Expected FieldSites")
    if (
        not isinstance(pole_longitudes, Mapping)
        or set(pole_longitudes) - set(sites.ids)
        or any(x is None for x in pole_longitudes.values())
    ):
        raise ValueError("Expected pole longitudes keyed by evaluation identity")
    if tide_system not in ("zero-tide", "mean-tide", "tide-free"):
        raise ValueError("Specify a known permanent tide convention")
    potential, rows, missing = _site_observables(
        model,
        sites,
        omega=omega,
        tide_system=tide_system,
        mask=mask,
        pole_longitudes=pole_longitudes,
        block_size=block_size,
        measured=True,
    )
    ids = potential.ids

    def acceleration(column):
        components = tuple(
            ObservationVector(
                ids, Quantity.stack(row[column][axis] for row in rows), missing
            )
            for axis in range(3)
        )
        return VectorSamples(sites, components, "NED")

    return _SiteEvaluation(
        model,
        sites,
        potential,
        acceleration(2),
        acceleration(3),
        acceleration(4),
        None if omega is None else omega.to(u.rad / u.s),
        MappingProxyType(
            {key: angle.to(u.rad) for key, angle in pole_longitudes.items()}
        ),
    )
