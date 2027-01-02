"""Coordinate axis conventions for an explicitly supplied planetary body."""

import numpy as np
from thegeodesy import u

from ._body_coordinates import _body_coordinates, _coordinate_magnitudes


def _body_axes(
    model,
    *,
    ids,
    angles,
    axis_order,
    vertical,
    latitude_kind,
    longitude_direction,
    ellipsoid,
    frame,
    epoch,
    spin,
):
    """Transform ordered planetary angular coordinates to labelled positions.

    Parameters
    ----------
    model : GravityModel
        Supplied model declaring the central body and body-fixed frame.
        Its expansion radius is not the geometric reference surface.
    ids : iterable of str
        Unique ordered site identifiers, one per coordinate pair.
    angles : pint.Quantity
        Array of shape (number of sites, 2), in angular units.
    axis_order : {'lat-lon', 'lon-lat'}
        Meaning of the two columns, without inference from their values.
    vertical : pint.Quantity
        One signed ellipsoidal height per planetographic site, or positive
        centre distance per planetocentric site, in length units.
    latitude_kind : {'planetographic', 'planetocentric', 'geodetic'}
        Planetographic latitude is the ellipsoidal normal latitude, like
        geodetic latitude, on the supplied axisymmetric reference surface.
    longitude_direction : {'east', 'west'}
        Direction of positive input longitude.
    ellipsoid : thegeodesy.geometry.Ellipsoid
        Explicit spherical or oblate reference geometry of the same body.
        Triaxial geometry is not supported.
    frame : str
        Explicit right-handed body-fixed frame, matching the model.
    epoch : thegeodesy.referencing.Epoch
        Scalar coordinate epoch; no frame or epoch transformation is inferred.
    spin : pint.Quantity
        Signed scalar angular rate about the declared +Z axis. Negative is
        retrograde, positive prograde, and zero denotes no rotation.

    Returns
    -------
    tuple
        Site IDs, Cartesian Position objects, signed supplied spin and
        non-negative spin magnitude in rad/s, in that order. The positions
        also expose geodetic and spherical coordinates. Longitude is always
        east-positive internally, independent of the spin direction.

    Notes
    -----
    Longitudes separated by a full revolution identify the same physical
    location; neither an axis-order change nor retrograde spin changes the
    physical axes. At a pole the Cartesian position is independent of
    longitude. A separate meridian is needed for any local directional
    basis there. No centrifugal or gravity field is evaluated.

    Examples
    --------
    >>> from thegeodesy.geometry import Ellipsoid
    >>> from thegeodesy.numerics import Harmonics
    >>> from thegeodesy.referencing import Epoch
    >>> from pygeoid.models import GravityModel
    >>> model = GravityModel(name="S", body="Test", frame="F", tide_system=None,
    ...     gm=4*u.m**3/u.s**2, radius=3*u.m, coefficients=Harmonics([1], [0]))
    >>> ids, points, spin, speed = _body_axes(
    ...     model, ids=["p"], angles=[[90, 0]]*u.deg, axis_order="lon-lat",
    ...     vertical=[2]*u.m, latitude_kind="planetocentric",
    ...     longitude_direction="west", ellipsoid=Ellipsoid("S", "Test", 2*u.m, 0),
    ...     frame="F", epoch=Epoch(2451545, scale="tt"), spin=-1*u.rad/u.s)
    >>> points[0].xyz.nominal.m_as(u.m).tolist()
    [0.0, -2.0, 0.0]
    """
    if axis_order not in ("lat-lon", "lon-lat") or latitude_kind not in (
        "planetographic",
        "planetocentric",
        "geodetic",
    ):
        raise ValueError("Invalid explicit angular axis convention")
    if not isinstance(angles, u.Quantity):
        raise TypeError("Explicit angular units required")
    shape = np.shape(angles.magnitude)
    if len(shape) != 2 or shape[1] != 2:
        raise ValueError("Expected an ordered array of angular pairs")
    coordinates = _coordinate_magnitudes(angles, u.rad, shape)
    latitude, longitude = coordinates.T
    if axis_order == "lon-lat":
        latitude, longitude = longitude, latitude
    return _body_coordinates(
        model,
        ids=ids,
        latitude=latitude * u.rad,
        longitude=longitude * u.rad,
        vertical=vertical,
        latitude_kind="geodetic"
        if latitude_kind == "planetographic"
        else latitude_kind,
        longitude_direction=longitude_direction,
        ellipsoid=ellipsoid,
        frame=frame,
        epoch=epoch,
        spin=spin,
    )
