"""Laplace's tidal representation."""

import numpy as np
from astropy.coordinates import ITRS, get_body, solar_system_ephemeris
from astropy.time import Time

from pygeoid.conventions import units as u
from pygeoid.conventions.constants import de440, g0, iers2010


def _zonal(lat, declination):
    return 3 * (1 / 3 - np.sin(declination) ** 2) * (1 / 3 - np.sin(lat) ** 2)


def _zonal_dlat(lat, declination):
    return 3 * (1 / 3 - np.sin(declination) ** 2) * (-np.sin(2 * lat))


def _tesseral(lat, declination, hour_angle):
    return np.sin(2 * lat) * np.sin(2 * declination) * np.cos(hour_angle)


def _tesseral_dlat(lat, declination, hour_angle):
    return 2 * np.cos(2 * lat) * np.sin(2 * declination) * np.cos(hour_angle)


def _tesseral_dlon(lat, declination, hour_angle):
    return np.sin(2 * lat) * np.sin(2 * declination) * -np.sin(hour_angle)


def _sectorial(lat, declination, hour_angle):
    return np.cos(lat) ** 2 * np.cos(declination) ** 2 * np.cos(2 * hour_angle)


def _sectorial_dlat(lat, declination, hour_angle):
    return -np.sin(2 * lat) * np.cos(declination) ** 2 * np.cos(2 * hour_angle)


def _sectorial_dlon(lat, declination, hour_angle):
    return np.cos(lat) ** 2 * np.cos(declination) ** 2 * -2 * np.sin(2 * hour_angle)


def _doodson(point_distance, body_distance, body_gm):
    return 3 / 4 * body_gm * point_distance**2 / body_distance**3


def _doodson_dr(point_distance, body_distance, body_gm):
    return 3 / 2 * body_gm * point_distance / body_distance**3


_potential_parts = {
    "tesseral": _tesseral,
    "sectorial": _sectorial,
    "zonal": _zonal,
    "doodson": _doodson,
}

_potential_dlat_parts = {
    "tesseral": _tesseral_dlat,
    "sectorial": _sectorial_dlat,
    "zonal": _zonal_dlat,
    "doodson": _doodson,
}

_potential_dlon_parts = {
    "tesseral": _tesseral_dlon,
    "sectorial": _sectorial_dlon,
    "zonal": None,
    "doodson": _doodson,
}

_potential_dr_parts = {
    "tesseral": _tesseral,
    "sectorial": _sectorial,
    "zonal": _zonal,
    "doodson": _doodson_dr,
}

_func_parts = {
    "potential": _potential_parts,
    "potential_dlat": _potential_dlat_parts,
    "potential_dlon": _potential_dlon_parts,
    "potential_dr": _potential_dr_parts,
}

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


class LaplaceTidalEquation:
    r"""Evaluate the degree-two tide and its effects using Laplace's representation.

    The full tide includes the permanent contribution. Subtracting the
    modelled effect also removes this contribution. Account for it separately
    when working in the mean or zero tide system.

    Parameters
    ----------
    bodies : list, optional
        List of solar system bodies, the total tide from which will be taken
        into account. By default, only the tides from the Moon and the Sun
        is accounted since they are the largest.
    parts : list, optional
        Which parts of Laplace's tidal equation are involved. There are 'zonal',
        'tesseral' and 'sectorial' parts. By default, all parts are included.
    love : dict, optional
        Approximate Love numbers for elastic deformation calculations. This
        dictionary should contain 'k', 'l' and 'h' numbers of the second degree.
        Default values are taken from IERS Conventions 2010.
    gravimetric_factor : float, optional
        Gravimetric factor (delta). If None it will be calculated from Love
        numbers as delta = 1 + h - 3/2*k. Default value is approximate gravimetric
        factor from PREM model.
    diminishing_factor : float, optional
        Diminishing factor (gamma). If None then it will be calculated from Love
        numbers as gamma = 1 + k - h. Default value is approximate diminishing
        factor from PREM model.
    ephemeris : str, optional
        Ephemeris to use. If not given, use the one set with
        ``astropy.coordinates.solar_system_ephemeris.set`` (which is
        set to 'builtin' by default).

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
    Check that Astropy's built-in ephemeris covers the two default
    tide-generating bodies, the Moon and the Sun.

    >>> from astropy.coordinates import solar_system_ephemeris
    >>> with solar_system_ephemeris.set("builtin"):
    ...     bodies = solar_system_ephemeris.bodies
    >>> "moon" in bodies and "sun" in bodies
    True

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

        solar_system_ephemeris.set(ephemeris)
        self.ephemeris = ephemeris

        for body in self.bodies:
            if body.lower() == "pluto":
                raise ValueError("Pluto? Seriosly? No way. It is not even a planet!")
            if body.lower() in ("earth", "earth-moon-barycenter"):
                raise ValueError(
                    f"Do not include '{body}' for calculation of the Earth tides!"
                )
            if body.lower() not in solar_system_ephemeris.bodies:
                raise ValueError(f"There is no ephemeris for {body}!")
            if body.lower() not in _body_gm:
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
        """Get position of the solar system bodies from Astropy."""
        return [
            get_body(body, time, ephemeris=self.ephemeris).transform_to(ITRS)
            for body in self.bodies
        ]

    def _get_bodies_gm(self):
        """Get GM of the solar system bodies."""
        return [_body_gm[body] for body in self.bodies]

    def _functional(self, time, lat, lon, r, functional_name):
        """Calculate tidal potenial functionals."""
        out = []
        bodies = self._get_bodies(time)
        for idx, body in enumerate(bodies):
            body_gm = self.bodies_gm[idx]
            body_lat = body.spherical.lat
            body_lon = body.spherical.lon
            body_r = body.spherical.distance

            body_out = 0
            if "tesseral" in self.parts or "sectorial" in self.parts:
                hour_angle = lon - body_lon
                if "tesseral" in self.parts:
                    body_out += _func_parts[functional_name]["tesseral"](
                        lat, body_lat, hour_angle
                    )
                if "sectorial" in self.parts:
                    body_out += _func_parts[functional_name]["sectorial"](
                        lat, body_lat, hour_angle
                    )

            if ("zonal" in self.parts) and (
                _func_parts[functional_name]["zonal"] is not None
            ):
                body_out += _func_parts[functional_name]["zonal"](lat, body_lat)

            body_out *= _func_parts[functional_name]["doodson"](r, body_r, body_gm)
            out.append(body_out)

        return sum(out)

    @u.quantity_input
    def potential(self, time: Time, lat: u.deg, lon: u.deg, r: u.m) -> u.m**2 / u.s**2:
        """Return the direct degree-two tidal potential.

        Parameters
        ----------
        time : ~astropy.time.Time
            Time of observation.
        lat : ~pygeoid.conventions.units.Quantity
            Geocentric (spherical) latitude.
        lon : ~pygeoid.conventions.units.Quantity
            Geocentric (spherical) longitude.
        r   : ~pygeoid.conventions.units.Quantity
            Geocentric radius (radial distance).

        Returns
        -------
        potential : ~pygeoid.conventions.units.Quantity
            Sum of the selected tidal terms in m²/s².

        """
        return self._functional(
            time=time, lat=lat, lon=lon, r=r, functional_name="potential"
        )

    @u.quantity_input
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
            Geocentric (spherical) longitude.
        r   : ~pygeoid.conventions.units.Quantity
            Geocentric radius (radial distance).

        Returns
        -------
        potential_dlat : ~pygeoid.conventions.units.Quantity
            Northward derivative per radian, expressed in m²/s².

        """
        return self._functional(
            time=time, lat=lat, lon=lon, r=r, functional_name="potential_dlat"
        )

    @u.quantity_input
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
            Geocentric (spherical) longitude.
        r   : ~pygeoid.conventions.units.Quantity
            Geocentric radius (radial distance).

        Returns
        -------
        potential_dlon : ~pygeoid.conventions.units.Quantity
            Eastward derivative per radian, expressed in m²/s².

        """
        return self._functional(
            time=time, lat=lat, lon=lon, r=r, functional_name="potential_dlon"
        )

    @u.quantity_input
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
            Geocentric (spherical) longitude.
        r   : ~pygeoid.conventions.units.Quantity
            Geocentric radius (radial distance).

        Returns
        -------
        potential_dr : ~pygeoid.conventions.units.Quantity
            Outward radial derivative in m/s².

        """
        return self._functional(
            time=time, lat=lat, lon=lon, r=r, functional_name="potential_dr"
        )

    @u.quantity_input
    def gradient(self, time: Time, lat: u.deg, lon: u.deg, r: u.m) -> u.m / u.s**2:
        """Return the magnitude of the direct tidal acceleration.

        Parameters
        ----------
        time : ~astropy.time.Time
            Time of observation.
        lat : ~pygeoid.conventions.units.Quantity
            Geocentric (spherical) latitude.
        lon : ~pygeoid.conventions.units.Quantity
            Geocentric (spherical) longitude.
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
        r_part = self.potential_r_derivative(time=time, lat=lat, lon=lon, r=r)
        lat_part = (
            1 / r * self.potential_lat_derivative(time=time, lat=lat, lon=lon, r=r)
        )
        lon_part = (
            1
            / (r * np.cos(lat))
            * self.potential_lon_derivative(time=time, lat=lat, lon=lon, r=r)
        )

        return np.sqrt(r_part**2 + lat_part**2 + lon_part**2)

    @u.quantity_input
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

        Direct effect is an equipotential surface deformation
        caused by tidal potential. Equilibrium tidal deformation is caused
        only by theoretical tide, elastic deformation takes into account
        the elastic properties of the Earth.

        Parameters
        ----------
        time : ~astropy.time.Time
            Time of observation.
        lat : ~pygeoid.conventions.units.Quantity
            Geocentric (spherical) latitude.
        lon : ~pygeoid.conventions.units.Quantity
            Geocentric (spherical) longitude.
        r   : ~pygeoid.conventions.units.Quantity
            Geocentric radius (radial distance).
        gravity : ~pygeoid.conventions.units.Quantity
            Mean global gravity of the Earth.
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
        if elastic:
            love = self.love
        else:
            love = {"l": 1.0, "h": 1.0}

        u_lat = self.potential_lat_derivative(time, lat, lon, r) * love["l"] / gravity
        u_lon = (
            self.potential_lon_derivative(time, lat, lon, r)
            * love["l"]
            / (gravity * np.cos(lat))
        )
        u_r = self.potential(time, lat, lon, r) * love["h"] / gravity

        return u.Quantity([u_lat, u_lon, u_r])

    @u.quantity_input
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
            Geocentric (spherical) longitude.
        r   : ~pygeoid.conventions.units.Quantity
            Geocentric radius (radial distance).

        Returns
        -------
        delta_potential : ~pygeoid.conventions.units.Quantity
            Indirect effect :math:`k_2 V_2` in m²/s², where :math:`V_2` is the
            direct tidal potential and :math:`k_2` is the potential Love number.

        """
        potential = self.potential(time, lat, lon, r)

        return potential * self.love["k"]

    @u.quantity_input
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
            Geocentric (spherical) longitude.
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
        radial_derivative = self.potential_r_derivative(
            time=time, lat=lat, lon=lon, r=r
        )

        if elastic:
            radial_derivative *= self.gravimetric_factor

        return -radial_derivative

    @u.quantity_input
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
            Geocentric (spherical) longitude.
        r   : ~pygeoid.conventions.units.Quantity
            Geocentric radius (radial distance).
        azimuth : ~pygeoid.conventions.units.Quantity, optional
            Direction clockwise from north. The default is None.
        gravity : ~pygeoid.conventions.units.Quantity, optional
            Mean global gravity of the Earth.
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
        xi = -self.potential_lat_derivative(time=time, lat=lat, lon=lon, r=r)
        eta = (
            -1
            / np.cos(lat)
            * self.potential_lon_derivative(time=time, lat=lat, lon=lon, r=r)
        )

        if azimuth is not None:
            g_hor = np.cos(azimuth) * xi + np.sin(azimuth) * eta
        else:
            g_hor = np.sqrt(xi**2 + eta**2)

        tilt = g_hor / (r * gravity)

        if elastic:
            tilt *= -self.diminishing_factor

        return tilt

    @u.quantity_input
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
            Geocentric (spherical) longitude.
        r   : ~pygeoid.conventions.units.Quantity
            Geocentric radius (radial distance).
        gravity : ~pygeoid.conventions.units.Quantity, optional
            Mean global gravity of the Earth.

        Returns
        -------
        delta_geoid : ~pygeoid.conventions.units.Quantity
            Change in geoidal height :math:`(1 + k_2) V_2 / g` in metres.

        """
        potential = self.potential(time, lat, lon, r)

        return (1 + self.love["k"]) / gravity * potential

    @u.quantity_input
    def physical_height(
        self, time: Time, lat: u.deg, lon: u.deg, r: u.m, gravity: u.m / u.s**2 = g0
    ) -> u.m:
        """Return tidal variation of the (absolute) physical heights.

        Tidal variations of physically defined heights like
        orthometric, normal, or normal-orthometric heights can be
        derived as the difference between ellipsoidal and geoidal heights.

        Parameters
        ----------
        time : ~astropy.time.Time
            Time of observation.
        lat : ~pygeoid.conventions.units.Quantity
            Geocentric (spherical) latitude.
        lon : ~pygeoid.conventions.units.Quantity
            Geocentric (spherical) longitude.
        r   : ~pygeoid.conventions.units.Quantity
            Geocentric radius (radial distance).
        gravity : ~pygeoid.conventions.units.Quantity, optional
            Mean global gravity of the Earth.

        Returns
        -------
        delta_h : ~pygeoid.conventions.units.Quantity
            Change in physical height in metres, equal to the negative of
            the diminishing factor times :math:`V_2 / g`.

        """
        potential = self.potential(time, lat, lon, r)

        return -self.diminishing_factor / gravity * potential

    @u.quantity_input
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
        """Return tidal variation of the physical heights difference.

        Parameters
        ----------
        time : ~astropy.time.Time
            Time of observation.
        lat : ~pygeoid.conventions.units.Quantity
            Geocentric (spherical) latitude.
        lon : ~pygeoid.conventions.units.Quantity
            Geocentric (spherical) longitude.
        r   : ~pygeoid.conventions.units.Quantity
            Geocentric radius (radial distance).
        azimuth : ~pygeoid.conventions.units.Quantity
            Azimuth of the levelling line clockwise from north.
        length : ~pygeoid.conventions.units.Quantity
            Length of the levelling line.
        gravity : ~pygeoid.conventions.units.Quantity, optional
            Mean global gravity of the Earth.

        Returns
        -------
        delta_h : ~pygeoid.conventions.units.Quantity
            Change in the end height minus the start height in metres,
            assuming constant elastic tilt along the line.

        """
        tilt = self.tilt(
            time=time,
            lat=lat,
            lon=lon,
            r=r,
            azimuth=azimuth,
            gravity=gravity,
            elastic=True,
        )

        return -length * tilt
