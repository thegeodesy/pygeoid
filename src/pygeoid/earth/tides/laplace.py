"""Laplace's tidal representation."""

from functools import wraps
from threading import RLock

import numpy as np
from astropy.coordinates import ITRS, get_body, solar_system_ephemeris
from astropy.time import Time
from astropy.utils import data, iers
from astropy.utils.masked import Masked
from thegeodesy import u as shared
from thegeodesy.earth import tide_response
from thegeodesy.gravity import TidalField, degree_two_tide, spherical_frame

from pygeoid.conventions import units as u
from pygeoid.conventions.constants import de440, g0, iers2010

# Astropy's temporary download settings are process-wide. Overlapping
# lookups must not restore one another's settings out of order.
_lookup_lock = RLock()

_body_gm = {
    "moon": de440.GM_moon,
    "sun": de440.GM_sun,
    "mercury": de440.GM_mercury,
    "venus": de440.GM_venus,
    "mars": de440.GM_mars_system,
    "jupiter": de440.GM_jupiter_system,
    "saturn": de440.GM_saturn_system,
    "uranus": de440.GM_uranus_system,
    "neptune": de440.GM_neptune_system,
}


class _Samples:
    """Keep absent samples out of the finite field calculation."""

    def __init__(self):
        self.mask = None
        self.missing = None
        self.empty = ()

    def prepare(self, value):
        if isinstance(value, Time) and value.masked:
            self.mask = value.mask if self.mask is None else self.mask | value.mask
            return value.unmasked
        if not isinstance(value, u.Quantity):
            return value
        if value.dtype.kind == "f" and value.dtype.itemsize < 8:
            value = value.astype(float)
        # Use a valid angle or positive scale only for discarded samples.
        # Keep the axes so that station and epoch pairs survive.
        fill = 0 if value.unit.is_equivalent(u.rad) else 1
        if isinstance(value, Masked):
            self.mask = value.mask if self.mask is None else self.mask | value.mask
            value = value.filled(fill * value.unit)
        if not value.size:
            self.empty = np.broadcast_shapes(self.empty, value.shape)
            return np.full((1,) * value.ndim, fill) * value.unit
        invalid = np.isnan(value.value)
        if np.any(invalid):
            self.missing = invalid if self.missing is None else self.missing | invalid
            value = np.where(invalid, fill, value.value) * value.unit
        return value

    def restore(self, result):
        if self.empty:
            shape = np.broadcast_shapes(result.shape, self.empty)
            result = np.empty(shape) * result.unit
        if self.missing is not None:
            result = np.where(self.missing, np.nan, result.value) * result.unit
        if self.mask is not None:
            result = Masked(result, mask=np.broadcast_to(self.mask, result.shape))
        return result


def _tidal_quantity(method):
    """Validate Astropy inputs and preserve masked and empty selections."""

    @wraps(method)
    def evaluate(self, *args, **kwargs):
        samples = _Samples()
        result = method(
            self,
            *(samples.prepare(value) for value in args),
            **{key: samples.prepare(value) for key, value in kwargs.items()},
        )
        return samples.restore(result)

    return u.quantity_input(evaluate)


def _latitude(lat):
    # A conversion from another angular unit can overshoot a pole by one ulp.
    angle = lat.to_value(u.rad)
    pole = np.pi / 2
    return np.where(
        abs(angle) == np.nextafter(pole, np.inf), np.copysign(pole, angle), angle
    )


class LaplaceTidalEquation:
    r"""Evaluate the degree-two tide and its effects using Laplace's representation.

    Station coordinates are geocentric latitude, east longitude and radius.
    Longitude fixes the local meridian at either pole. Station and epoch
    arrays broadcast, with matching dimensions paired. Derivatives hold
    the body vectors and station axes fixed. This compatibility interface
    uses the apparent positions from `astropy.coordinates.get_body`, including
    light travel time to the observer, transformed to ITRS. For simultaneous
    geometric positions use `pygeoid.reductions.tide_reduction`. Masked and
    NaN coordinates propagate to the corresponding output samples.

    The full tide includes the permanent contribution. Subtracting the
    modelled effect also removes this contribution. Account for it separately
    when working in the mean or zero tide system.

    Parameters
    ----------
    bodies : list, optional
        Tide-generating bodies. The default includes the Moon and Sun.
    parts : list, optional
        Select 'zonal', 'tesseral' and 'sectorial' terms. The default
        includes all three. Repeats count once and an empty list gives zero.
    love : dict, optional
        Approximate Love numbers for elastic deformation calculations. This
        dictionary should contain 'k', 'l' and 'h' numbers of the second degree.
        Default values are taken from IERS Conventions 2010.
    gravimetric_factor : float, optional
        Use 1.1563 by default or pass None to derive 1 + h − 3k/2.
    diminishing_factor : float, optional
        Use 0.6947 by default or pass None to derive 1 + k − h.
    ephemeris : str, optional
        Use the current Astropy selection (initially 'builtin'). If given,
        the name must match `astropy.coordinates.solar_system_ephemeris`
        at evaluation. Astropy also uses that selection to transform the
        positions. Select any local JPL kernel in the caller's Astropy
        context. PyGeoid leaves the selection unchanged and temporarily
        disables process-wide Astropy downloads during each lookup.
        For replay, also use the original Earth orientation table.

    Raises
    ------
    ValueError
        If the bodies, parts or Love numbers are invalid, or the requested
        ephemeris differs from the Astropy selection during evaluation.

    Notes
    -----
    For a body with gravitational parameter :math:`GM` (m³/s²) at geocentric
    distance :math:`d` and a station at radius :math:`r < d` (both in metres),
    the degree-two part of the Newtonian potential is

    .. math::

        V_2 = \frac{GM r^2}{d^3} P_2(\cos\psi), \qquad
        P_2(x) = (3x^2 - 1)/2.

    The cosine of the angular separation :math:`\psi` is the dot product
    of the unit vectors in equation (7.5) of [1]_. With station and body
    geocentric latitudes :math:`\phi,\delta` in ITRS and east longitude difference
    :math:`H` (station minus body),
    :math:`\cos\psi = \sin\phi\sin\delta + \cos\phi\cos\delta\cos H`.
    Expanding the square gives a zonal term independent of :math:`H`, a
    tesseral term in :math:`\cos H` and a sectorial term in :math:`\cos 2H`.
    The zonal term is :math:`(GM r^2/d^3) P_2(\sin\phi) P_2(\sin\delta)`.
    All three terms use Doodson's common factor :math:`3GM r^2/(4d^3)`.

    This approximation uses a single potential Love number :math:`k_2`
    for all three orders. The default is the elastic zonal value in
    Table 6.3 of [1]_. The surface potential induced by deformation is
    :math:`k_2 V_2` under this simplification of equation (6.6).

    References
    ----------
    .. [1] Petit, G. and Luzum, B. (eds.) (2010). IERS Conventions (2010).
           IERS Technical Note 36, equations (6.6) and (7.5), Table 6.3.
           https://www.iers.org/iers/en/publications/technicalnotes/tn36

    - Melchior, P. (1983), The Tides of the Planet Earth.
      2nd edition, Pergamon Press.

    Examples
    --------
    >>> from astropy import units as u
    >>> from astropy.time import Time
    >>> from pygeoid.earth.tides.laplace import LaplaceTidalEquation
    >>> station = (Time("2017-06-10", scale="tt"), 45*u.deg, 0*u.deg, 6371*u.km)
    >>> tide = LaplaceTidalEquation(ephemeris="builtin")
    >>> tide.displacement(*station).shape
    (3,)

    """

    def __init__(
        self,
        bodies: list = ["moon", "sun"],
        parts: list = ["zonal", "tesseral", "sectorial"],
        love: dict = iers2010.DEGREE2_LOVE_NUMBERS,
        gravimetric_factor: float = 1.1563,
        diminishing_factor: float = 0.6947,
        ephemeris: str = None,
    ):

        self.bodies = [body.lower() for body in bodies]

        self.ephemeris = ephemeris

        for body in self.bodies:
            if body.lower() == "pluto":
                raise ValueError("Pluto? Seriosly? No way. It is not even a planet!")
            if body.lower() in ("earth", "earth-moon-barycenter"):
                raise ValueError(
                    f"Do not include '{body}' for calculation of the Earth tides!"
                )
            if body not in _body_gm:
                raise ValueError(f"There is no GM for {body}!")

        for part in parts:
            if part not in ("zonal", "tesseral", "sectorial"):
                raise ValueError("There are only zonal, tessseral and sectorial parts!")
        self.parts = parts

        if not all(item in love for item in ("k", "l", "h")):
            raise ValueError('All Love ("k", "l", "h") numbers should be specified!')

        self.love = love

        if gravimetric_factor is None:
            self.gravimetric_factor = 1 + self.love["h"] - 3 / 2 * self.love["k"]
        else:
            self.gravimetric_factor = gravimetric_factor

        if diminishing_factor is None:
            self.diminishing_factor = 1 + self.love["k"] - self.love["h"]
        else:
            self.diminishing_factor = diminishing_factor

        self.bodies_gm = self._get_bodies_gm()

    def _get_bodies(self, time):
        """Return apparent ITRS positions using locally available data."""
        with (
            _lookup_lock,
            iers.conf.set_temp("auto_download", False),
            data.conf.set_temp("allow_internet", False),
        ):
            if (
                self.ephemeris is not None
                and self.ephemeris != solar_system_ephemeris.get()
            ):
                raise ValueError(
                    "Select the same ephemeris in astropy.coordinates."
                    "solar_system_ephemeris for body and frame calculations"
                )
            return [
                get_body(body, time, ephemeris=self.ephemeris).transform_to(ITRS)
                for body in self.bodies
            ]

    def _get_bodies_gm(self):
        """Get GM of the solar system bodies."""
        return [_body_gm[body] for body in self.bodies]

    def _field(self, time, lat, lon, r, *parameters):
        """Pair apparent ITRS vectors with their current gravitational parameters."""
        phi, lam = np.broadcast_arrays(_latitude(lat), lon.to_value(u.rad))
        frame = spherical_frame(phi * shared.rad, lam * shared.rad)
        radius = r.to_value(u.m)
        shape = np.broadcast_shapes(
            frame.shape[:-2], np.shape(radius), *(np.shape(x) for x in parameters)
        )
        position = np.broadcast_to(radius, shape)[..., None] * frame[..., 0, :]

        sources = {}
        for index, (name, body, gm) in enumerate(
            zip(self.bodies, self._get_bodies(time), self.bodies_gm, strict=True)
        ):
            xyz = body.cartesian.get_xyz(xyz_axis=-1).to_value(u.m)
            key = name if name not in sources else f"{name}-{index}"
            sources[key] = (
                xyz * shared.m,
                gm.to_value(u.m**3 / u.s**2) * shared.m**3 / shared.s**2,
            )

        terms = tuple(dict.fromkeys(self.parts))
        if terms:
            return degree_two_tide(position * shared.m, sources, terms=terms), frame

        # The shared field evaluator requires at least one order. The legacy
        # empty sum has zero derivatives at every station and epoch.
        shape = np.broadcast_shapes(shape, *(v.shape[:-1] for v, _ in sources.values()))
        field = TidalField(
            position=np.broadcast_to(position, (*shape, 3)) * shared.m,
            potential=np.zeros(shape) * shared.m**2 / shared.s**2,
            gradient=np.zeros((*shape, 3)) * shared.m / shared.s**2,
            hessian=np.zeros((*shape, 3, 3)) / shared.s**2,
            contributions={},
            terms=(),
        )
        return field, frame

    def _components(self, time, lat, lon, r):
        """Project the Cartesian acceleration onto fixed radial, north and east axes."""
        field, frame = self._field(time, lat, lon, r)
        local = np.einsum("...ij,...j->...i", frame, field.gradient.magnitude)
        return np.moveaxis(local, -1, 0) * u.m / u.s**2

    def _response(self, time, lat, lon, r, gravity=g0, **factors):
        # Broadcast only the factors used by this observable. In particular
        # latitude-dependent displacement numbers do not set the geoid shape.
        samples = _Samples()
        for name, value in factors.items():
            if not isinstance(value, u.Quantity):
                value = u.Quantity(value)
            factors[name] = samples.prepare(value).to_value(u.one)
        g = gravity.to_value(u.m / u.s**2)
        field, _ = self._field(time, lat, lon, r, g, *factors.values())
        response = tide_response(
            field,
            gravity=g * shared.m / shared.s**2,
            **factors,
            pole_longitude=lon.to_value(u.rad) * shared.rad,
        )
        return response, samples.restore

    @_tidal_quantity
    def potential(self, time: Time, lat: u.deg, lon: u.deg, r: u.m) -> u.m**2 / u.s**2:
        """Return the direct degree-two tidal potential.

        Parameters
        ----------
        time : ~astropy.time.Time
            Time of observation.
        lat : ~pygeoid.conventions.units.Quantity
            Geocentric (spherical) latitude.
        lon : ~pygeoid.conventions.units.Quantity
            East longitude.
        r   : ~pygeoid.conventions.units.Quantity
            Geocentric radius (radial distance).

        Returns
        -------
        potential : ~pygeoid.conventions.units.Quantity
            Sum of the selected tidal terms in m²/s².

        """
        field, _ = self._field(time, lat, lon, r)
        return field.potential.magnitude * u.m**2 / u.s**2

    @_tidal_quantity
    def potential_lat_derivative(
        self, time: Time, lat: u.deg, lon: u.deg, r: u.m
    ) -> u.m**2 / u.s**2:
        """Return tidal potential latitude derivative.

        Parameters
        ----------
        time : ~astropy.time.Time
            Time of observation.
        lat : ~pygeoid.conventions.units.Quantity
            Geocentric (spherical) latitude.
        lon : ~pygeoid.conventions.units.Quantity
            East longitude.
        r   : ~pygeoid.conventions.units.Quantity
            Geocentric radius (radial distance).

        Returns
        -------
        potential_dlat : ~pygeoid.conventions.units.Quantity
            Northward derivative per radian, expressed in m²/s².

        """
        return r * self._components(time, lat, lon, r)[1]

    @_tidal_quantity
    def potential_lon_derivative(
        self, time: Time, lat: u.deg, lon: u.deg, r: u.m
    ) -> u.m**2 / u.s**2:
        """Return tidal potential longitude derivative.

        Parameters
        ----------
        time : ~astropy.time.Time
            Time of observation.
        lat : ~pygeoid.conventions.units.Quantity
            Geocentric (spherical) latitude.
        lon : ~pygeoid.conventions.units.Quantity
            East longitude.
        r   : ~pygeoid.conventions.units.Quantity
            Geocentric radius (radial distance).

        Returns
        -------
        potential_dlon : ~pygeoid.conventions.units.Quantity
            Eastward derivative per radian, expressed in m²/s².

        """
        phi = _latitude(lat)
        parallel_radius = np.where(np.abs(phi) == np.pi / 2, 0, np.cos(phi)) * r
        return parallel_radius * self._components(time, lat, lon, r)[2]

    @_tidal_quantity
    def potential_r_derivative(
        self, time: Time, lat: u.deg, lon: u.deg, r: u.m
    ) -> u.m / u.s**2:
        """Return tidal potential radial derivative.

        Parameters
        ----------
        time : ~astropy.time.Time
            Time of observation.
        lat : ~pygeoid.conventions.units.Quantity
            Geocentric (spherical) latitude.
        lon : ~pygeoid.conventions.units.Quantity
            East longitude.
        r   : ~pygeoid.conventions.units.Quantity
            Geocentric radius (radial distance).

        Returns
        -------
        potential_dr : ~pygeoid.conventions.units.Quantity
            Outward radial derivative in m/s².

        """
        return self._components(time, lat, lon, r)[0]

    @_tidal_quantity
    def gradient(self, time: Time, lat: u.deg, lon: u.deg, r: u.m) -> u.m / u.s**2:
        """Return the magnitude of the direct tidal acceleration.

        Parameters
        ----------
        time : ~astropy.time.Time
            Time of observation.
        lat : ~pygeoid.conventions.units.Quantity
            Geocentric (spherical) latitude.
        lon : ~pygeoid.conventions.units.Quantity
            East longitude.
        r   : ~pygeoid.conventions.units.Quantity
            Geocentric radius (radial distance).

        Returns
        -------
        grad : ~pygeoid.conventions.units.Quantity
            Euclidean norm of the radial, north and east components in m/s².
            The north and east components are the angular derivatives per
            radian divided by the station radius and the radius of the
            parallel, respectively.

        """
        field, _ = self._field(time, lat, lon, r)
        return np.linalg.norm(field.gradient.magnitude, axis=-1) * u.m / u.s**2

    @_tidal_quantity
    def displacement(
        self,
        time: Time,
        lat: u.deg,
        lon: u.deg,
        r: u.m,
        gravity: u.m / u.s**2 = g0,
        elastic: bool = True,
    ) -> u.m:
        """Return direct tidal deformation for elastic or equilibrium Earth.

        With elastic=False the equilibrium tide uses h = l = 1.

        Parameters
        ----------
        time : ~astropy.time.Time
            Time of observation.
        lat : ~pygeoid.conventions.units.Quantity
            Geocentric (spherical) latitude.
        lon : ~pygeoid.conventions.units.Quantity
            East longitude.
        r   : ~pygeoid.conventions.units.Quantity
            Geocentric radius (radial distance).
        gravity : ~pygeoid.conventions.units.Quantity
            Positive reference gravity, defaulting to standard gravity.
        elastic : bool, optional
            If True, elastic deformation (with approximate Love numbers)
            will be returned, otherwise equilibrium deformation.
            Default is True.

        Returns
        -------
        displacement : ~pygeoid.conventions.units.Quantity
            Displacements in metres along the north, east and outward radial
            axes, in that order along the first dimension.

        """
        response, restore = self._response(
            time,
            lat,
            lon,
            r,
            gravity,
            h2=self.love["h"] if elastic else 1,
            l2=self.love["l"] if elastic else 1,
        )
        return restore(np.moveaxis(response.displacement.magnitude, -1, 0) * u.m)

    @_tidal_quantity
    def deformation_potential(
        self, time: Time, lat: u.deg, lon: u.deg, r: u.m
    ) -> u.m**2 / u.s**2:
        """Return the surface potential induced by tidal deformation.

        Parameters
        ----------
        time : ~astropy.time.Time
            Time of observation.
        lat : ~pygeoid.conventions.units.Quantity
            Geocentric (spherical) latitude.
        lon : ~pygeoid.conventions.units.Quantity
            East longitude.
        r   : ~pygeoid.conventions.units.Quantity
            Geocentric radius (radial distance).

        Returns
        -------
        delta_potential : ~pygeoid.conventions.units.Quantity
            Indirect effect :math:`k_2 V_2` in m²/s², where :math:`V_2` is the
            direct tidal potential and :math:`k_2` is the potential Love number.

        """
        response, restore = self._response(time, lat, lon, r, k2=self.love["k"])
        return restore(response.deformation_potential.magnitude * u.m**2 / u.s**2)

    @_tidal_quantity
    def gravity(
        self, time: Time, lat: u.deg, lon: u.deg, r: u.m, elastic: bool = True
    ) -> u.m / u.s**2:
        """Return tidal gravity variation.

        Parameters
        ----------
        time : ~astropy.time.Time
            Time of observation.
        lat : ~pygeoid.conventions.units.Quantity
            Geocentric (spherical) latitude.
        lon : ~pygeoid.conventions.units.Quantity
            East longitude.
        r   : ~pygeoid.conventions.units.Quantity
            Geocentric radius (radial distance).
        elastic : bool, optional
            If True then the Earth is elastic (deformable)
            and gravity change is multiplied by the gravimetric factor
            specified in the class instance.

        Returns
        -------
        delta_g : ~pygeoid.conventions.units.Quantity
            Change in inward gravity in m/s², positive towards the geocentre.

        """
        response, restore = self._response(
            time,
            lat,
            lon,
            r,
            gravimetric_factor=self.gravimetric_factor if elastic else 1,
        )
        return restore(response.gravity.magnitude * u.m / u.s**2)

    @_tidal_quantity
    def tilt(
        self,
        time: Time,
        lat: u.deg,
        lon: u.deg,
        r: u.m,
        azimuth: u.deg = None,
        gravity: u.m / u.s**2 = g0,
        elastic: bool = True,
    ) -> u.dimensionless_unscaled:
        """Return tidal tilt.

        Parameters
        ----------
        time : ~astropy.time.Time
            Time of observation.
        lat : ~pygeoid.conventions.units.Quantity
            Geocentric (spherical) latitude.
        lon : ~pygeoid.conventions.units.Quantity
            East longitude.
        r   : ~pygeoid.conventions.units.Quantity
            Geocentric radius (radial distance).
        azimuth : ~pygeoid.conventions.units.Quantity, optional
            Direction clockwise from north. The default is None.
        gravity : ~pygeoid.conventions.units.Quantity, optional
            Positive reference gravity, defaulting to standard gravity.
        elastic : bool, optional
            If True (default), multiply the rigid tilt by the negative of the
            configured diminishing factor.

        Returns
        -------
        tilt : ~pygeoid.conventions.units.Quantity
            Small angle in radians as a dimensionless quantity. The rigid
            tilt is the negative directional derivative of the potential
            divided by gravity. Without an azimuth the rigid tilt is the
            horizontal gradient magnitude divided by gravity.

        """
        response, restore = self._response(
            time,
            lat,
            lon,
            r,
            gravity,
            diminishing_factor=self.diminishing_factor if elastic else 1,
        )
        if azimuth is not None:
            directed = response.tilt_along(azimuth.to_value(u.rad) * shared.rad)
            return restore((1 if elastic else -1) * directed.magnitude * u.one)

        # Taking the norm loses the sign of a user-supplied negative factor.
        magnitude = np.linalg.norm(response.tilt.magnitude, axis=-1)
        if elastic:
            magnitude = -np.copysign(
                magnitude, u.Quantity(self.diminishing_factor).value
            )
        return restore(magnitude * u.one)

    @_tidal_quantity
    def geoidal_height(
        self, time: Time, lat: u.deg, lon: u.deg, r: u.m, gravity: u.m / u.s**2 = g0
    ) -> u.m:
        """Return tidal variation of the geoidal height.

        Geoidal heights are affected by direct and indirect effects.

        Parameters
        ----------
        time : ~astropy.time.Time
            Time of observation.
        lat : ~pygeoid.conventions.units.Quantity
            Geocentric (spherical) latitude.
        lon : ~pygeoid.conventions.units.Quantity
            East longitude.
        r   : ~pygeoid.conventions.units.Quantity
            Geocentric radius (radial distance).
        gravity : ~pygeoid.conventions.units.Quantity, optional
            Positive reference gravity, defaulting to standard gravity.

        Returns
        -------
        delta_geoid : ~pygeoid.conventions.units.Quantity
            Change in geoidal height :math:`(1 + k_2) V_2 / g` in metres.

        """
        response, restore = self._response(
            time, lat, lon, r, gravity, k2=self.love["k"]
        )
        return restore(response.geoid.magnitude * u.m)

    @_tidal_quantity
    def physical_height(
        self, time: Time, lat: u.deg, lon: u.deg, r: u.m, gravity: u.m / u.s**2 = g0
    ) -> u.m:
        """Return tidal variation of the (absolute) physical heights.

        With a diminishing factor derived from the Love numbers this is
        radial displacement minus geoid change. The historical default
        factor is specified independently and need not give that difference.

        Parameters
        ----------
        time : ~astropy.time.Time
            Time of observation.
        lat : ~pygeoid.conventions.units.Quantity
            Geocentric (spherical) latitude.
        lon : ~pygeoid.conventions.units.Quantity
            East longitude.
        r   : ~pygeoid.conventions.units.Quantity
            Geocentric radius (radial distance).
        gravity : ~pygeoid.conventions.units.Quantity, optional
            Positive reference gravity, defaulting to standard gravity.

        Returns
        -------
        delta_h : ~pygeoid.conventions.units.Quantity
            Change in physical height in metres, equal to the negative of
            the diminishing factor times :math:`V_2 / g`.

        """
        response, restore = self._response(
            time, lat, lon, r, gravity, diminishing_factor=self.diminishing_factor
        )
        return restore(response.physical_height.magnitude * u.m)

    @_tidal_quantity
    def physical_height_difference(
        self,
        time: Time,
        lat: u.deg,
        lon: u.deg,
        r: u.m,
        azimuth: u.deg,
        length: u.m,
        gravity: u.m / u.s**2 = g0,
    ) -> u.m:
        """Return the change in end height minus start height on a short line.

        Parameters
        ----------
        time : ~astropy.time.Time
            Time of observation.
        lat : ~pygeoid.conventions.units.Quantity
            Geocentric (spherical) latitude.
        lon : ~pygeoid.conventions.units.Quantity
            East longitude.
        r   : ~pygeoid.conventions.units.Quantity
            Geocentric radius (radial distance).
        azimuth : ~pygeoid.conventions.units.Quantity
            Azimuth of the levelling line clockwise from north.
        length : ~pygeoid.conventions.units.Quantity
            Length of the levelling line.
        gravity : ~pygeoid.conventions.units.Quantity, optional
            Positive reference gravity, defaulting to standard gravity.

        Returns
        -------
        delta_h : ~pygeoid.conventions.units.Quantity
            Change in the end height minus the start height in metres,
            assuming constant elastic tilt along the line.

        """
        response, restore = self._response(
            time, lat, lon, r, gravity, diminishing_factor=self.diminishing_factor
        )
        change = response.physical_height_difference(
            azimuth.to_value(u.rad) * shared.rad, length.to_value(u.m) * shared.m
        )
        return restore(change.magnitude * u.m)
