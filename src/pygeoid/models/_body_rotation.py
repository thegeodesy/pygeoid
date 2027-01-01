"""Gravitational and centrifugal potentials for explicit body-fixed sites."""

from dataclasses import replace
from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.fields import FieldSites
from thegeodesy.geometry import Site
from thegeodesy.gravity import HarmonicSamples, sample_harmonics
from thegeodesy.metrology import Quantity

from ._body_coordinates import _body_coordinates, _coordinate_magnitudes
from ._local_acceleration import _GravityRow, _total_gravity
from ._model import GravityModel


class _BodyRotation(NamedTuple):
    model: GravityModel
    sites: FieldSites
    spin: u.Quantity
    gravitational_samples: HarmonicSamples
    gravitational_potential: ObservationVector
    centrifugal_potential: ObservationVector
    total_potential: ObservationVector
    gravity: tuple[_GravityRow, ...]
    local_axes: str


def _body_rotation(
    model,
    *,
    ids,
    latitude,
    longitude,
    vertical,
    latitude_kind,
    longitude_direction,
    ellipsoid,
    frame,
    epoch,
    spin,
    pole_longitudes,
    block_size,
    mask=None,
):
    """Compose the supplied gravitational model and a vector spin.

    Parameters
    ----------
    model : GravityModel
        Static external model on the declared central body.
    ids : iterable of str
        Unique ordered evaluation IDs.
    latitude, longitude : pint.Quantity
        One-dimensional labelled coordinates in angular units.
    vertical : pint.Quantity
        Ellipsoidal height for geodetic latitude, or positive centre
        distance for planetocentric latitude.
    latitude_kind : {'geodetic', 'planetocentric'}
        Explicit latitude and vertical convention.
    longitude_direction : {'east', 'west'}
        Positive-longitude convention, independent of spin direction.
    ellipsoid : Ellipsoid
        Geometric reference surface, not the harmonic expansion radius.
    frame : str
        Body-fixed right-handed Cartesian frame matching the model.
    epoch : Epoch
        Explicit scalar coordinate epoch, without motion inference.
    spin : pint.Quantity
        Exact three-component angular velocity in the body-fixed frame,
        in rad/s or equivalent angular rate units.
    pole_longitudes : mapping
        Evaluation IDs to explicit east-positive NED reference meridians
        at poles, independent of the input longitude direction.
    block_size : int
        Maximum harmonic evaluation block size.
    mask : array-like of bool, optional
        Explicit excluded output rows; by default all supplied sites are
        active. Every coordinate must be valid even when masked.

    Returns
    -------
    _BodyRotation
        Model, original labelled sites, signed input spin, gravitational
        samples in the body-fixed frame, and separate labelled
        gravitational, centrifugal and total potentials in m²/s².
        Gravity rows give gravitational, centrifugal and combined
        accelerations in geodetic north, east, down axes (m/s²), total
        magnitude, and unit direction in those local axes or None if
        the total magnitude is zero. All row identities are retained.

    Notes
    -----
    The centrifugal potential is |spin × position|²/2. Its gradient
    and the gravitational gradient combine before taking their norm.
    Reversing the whole spin vector leaves these instantaneous effects
    unchanged; it does not reverse longitude or the coordinate frame.
    No reference frame, tide, orientation or epoch transformation
    is inferred. Coordinate support and spin are exact, and published
    coefficient sigmas do not establish covariance. Invalid central
    locations are refused; mathematical continuation below the
    expansion radius remains subject to the existing synthesis limits.
    The gravitational sampler requires nonzero gravitational acceleration
    at each input site. The combined acceleration can vanish if the
    centrifugal acceleration cancels gravity.

    Examples
    --------
    >>> from thegeodesy.geometry import Ellipsoid
    >>> from thegeodesy.referencing import Epoch
    >>> from thegeodesy.numerics import Harmonics
    >>> model = GravityModel(
    ...     name="S", body="Test", gm=4*u.m**3/u.s**2, radius=2*u.m,
    ...     frame="F", tide_system=None, coefficients=Harmonics([1], [0]))
    >>> result = _body_rotation(
    ...     model, ids=["p"], latitude=[0]*u.deg, longitude=[0]*u.deg,
    ...     vertical=[2]*u.m, latitude_kind="planetocentric",
    ...     longitude_direction="east", ellipsoid=Ellipsoid("S","Test",2*u.m,0),
    ...     frame="F", epoch=Epoch(2451545, scale="tt"),
    ...     spin=[0,0,0.25]*u.rad/u.s, pole_longitudes={}, block_size=1)
    >>> result.total_potential.values.nominal.magnitude.tolist()
    [2.125]
    >>> result.gravity[0].total.magnitude.tolist()
    [0.0, 0.0, 0.875]
    """
    if not isinstance(spin, u.Quantity):
        raise TypeError("Expected explicit body-fixed angular velocity")
    rate = _coordinate_magnitudes(spin * u.s, u.rad, (3,))
    if spin.to_base_units().units != u.rad / u.s or not np.isfinite(rate).all():
        raise ValueError("Expected a finite angular velocity vector")
    rate = _coordinate_magnitudes(spin, u.rad / u.s, (3,))

    # The existing coordinate helper takes a signed scalar spin solely
    # as evidence, not as a coordinate transformation. Use its z
    # component for that declaration and retain the full supplied vector
    # for the physical rotation below.
    labels, positions, _, _ = _body_coordinates(
        model,
        ids=ids,
        latitude=latitude,
        longitude=longitude,
        vertical=vertical,
        latitude_kind=latitude_kind,
        longitude_direction=longitude_direction,
        ellipsoid=ellipsoid,
        frame=frame,
        epoch=epoch,
        spin=rate[2] * u.rad / u.s,
    )
    sites = FieldSites(
        {
            key: Site(key, position)
            for key, position in zip(labels, positions, strict=True)
        }
    )
    if mask is None:
        mask = np.zeros(len(labels), dtype=bool)
    missing = np.asarray(mask)
    if (
        np.ma.is_masked(mask)
        or missing.dtype != bool
        or missing.shape != (len(labels),)
    ):
        raise ValueError("Invalid explicit site mask")
    missing = missing.copy()

    sample = sample_harmonics(
        model.coefficients,
        sites,
        body=model.body,
        gm=model.gm,
        reference_radius=model.radius,
        block_size=block_size,
    )
    # The existing body field has no mask argument. Preserve exclusion
    # evidence on the same evaluated sites without dropping any row.
    scalar, gradient = sample.field.samples, sample.field.gradient
    sample = replace(
        sample,
        field=replace(
            sample.field,
            samples=replace(scalar, rows=replace(scalar.rows, mask=missing)),
            gradient=replace(
                gradient,
                components=tuple(replace(c, mask=missing) for c in gradient.components),
            ),
        ),
        inward=replace(sample.inward, mask=missing),
        magnitude=replace(sample.magnitude, mask=missing),
    )
    gravity = _total_gravity(
        sample,
        missing,
        sites,
        body=model.body,
        omega=rate * u.rad / u.s,
        pole_longitudes=pole_longitudes,
    )
    pot = u.m**2 / u.s**2
    # _total_gravity supplies combined potential and local acceleration.
    # Compute its quadratic centrifugal term directly as a separate
    # output, rather than subtracting two rounded total potentials.
    xyz = sites.xyz.nominal.m_as(u.m).reshape(-1, 3)
    cross = np.cross(rate, xyz)
    with np.errstate(over="raise", invalid="raise"):
        centrifugal = 0.5 * np.sum(cross**2, axis=1)
    return _BodyRotation(
        model,
        sites,
        spin.copy(),
        sample,
        sample.field.samples.rows,
        ObservationVector(labels, Quantity.exact(centrifugal * pot), missing),
        ObservationVector(
            labels,
            Quantity.exact(
                np.array([row.potential.m_as(pot) for row in gravity]) * pot
            ),
            missing,
        ),
        gravity,
        "NED",
    )
