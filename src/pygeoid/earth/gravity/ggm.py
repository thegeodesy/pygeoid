import numpy as _np
from astropy.coordinates import SphericalDifferential
from thegeodesy import u as _units
from thegeodesy.gravity import GRS80 as _GRS80
from thegeodesy.gravity import LevelEllipsoid as _LevelEllipsoid
from thegeodesy.gravity import normal_field as _normal_field

from pygeoid.conventions import units as u
from pygeoid.conventions.constants.iers2010 import k20
from pygeoid.earth.gravity import spherical_harmonics as _expand
from pygeoid.earth.gravity.centrifugal import Centrifugal as _Centrifugal
from pygeoid.fields.potential.base import PotentialBase as _PotentialBase
from pygeoid.geometry import EllipsoidalHarmonicCoordinates as _Harmonic
from pygeoid.geometry import GeodeticCoordinates as _Geodetic
from pygeoid.geometry.surfaces import Ellipsoid as _Surface


def _gravity_coefficients(**kwargs):
    try:
        from pyshtools.shclasses import SHGravCoeffs
    except ModuleNotFoundError as exc:
        if exc.name not in ("pyshtools", "pyshtools.shclasses"):
            raise
        raise ImportError("Install pygeoid[harmonics] for gravity models") from exc
    return SHGravCoeffs.from_array(**kwargs)


class GlobalGravityFieldModel:
    """Class for working with the global gravity field models.

    Requires the ``pygeoid[harmonics]`` extra.

    The theory and formulas used by this class as in the ICGEM calculation
    service and described in the Scientific Technical Report STR09/02.

    Parameters
    ----------
    coeffs : ~pygeoid.conventions.units.Quantity
        Dimensionless fully normalised spherical harmonic coefficients with
        shape (2, lmax+1, lmax+1), where `lmax` is the maximum degree.
        The supplied degree-zero term is used as given. Set C00 to one
        for a unit monopole.
    gm : ~pygeoid.conventions.units.Quantity
        Gravitational parameter that is associated with the gravitational
        potential coefficients.
    r0 : ~pygeoid.conventions.units.Quantity
        Reference radius of the gravitational potential coefficients.
    tide_system : {'zero-tide', 'non-tidal'},
        Tide system of the model. Can be 'zero-tide', 'non-tidal' or None.
        Default is None, i.e. model's system is used. If the tide system
        is not defined, it will be impossible to convert between them.
    lmax : int, optional
        Maximum degree of the coefficients. Default is `None` (use all
        the coefficients).
    errors : ~pygeoid.conventions.units.Quantity
        Uncertainties of the spherical harmonic coefficients. It should have
        the same shape as `coeffs`.
    ell : thegeodesy.gravity.LevelEllipsoid, optional
        Reference normal field. Defaults to GRS80. Its surface defines
        the coordinates used for normal gravity and the ellipsoid normal.
        The model keeps its own gravitational parameter and radius.
    omega : ~pygeoid.conventions.units.Quantity
        Angular rotation rate of the body.

    References
    ----------
    - Barthelmes, Franz. "Definition of Functionals of the Geopotential
      and Their Calculation from Spherical Harmonic Models". Deutsches
      GeoForschungsZentrum (GFZ), 2013. https://doi.org/10.2312/GFZ.b103-0902-26.

    """

    @u.quantity_input
    def __init__(
        self,
        coeffs: u.dimensionless_unscaled,
        gm: u.m**3 / u.s**2,
        r0: u.m,
        tide_system: str = None,
        lmax: int = None,
        errors: bool = None,
        ell=None,
        omega: 1 / u.s = None,
    ):

        if tide_system in ("zero-tide", "non-tidal", None):
            self._tide_system = tide_system
        else:
            raise ValueError("Not a valid `tide_system`!")

        self._ell = _GRS80 if ell is None else ell
        if not isinstance(self._ell, _LevelEllipsoid):
            raise TypeError("Supply a thegeodesy.gravity.LevelEllipsoid")
        self._surface = _Surface(
            a=self._ell.a.m_as(_units.m) * u.m,
            f=self._ell.surface.flattening * u.dimensionless_unscaled,
        )
        if omega is None:
            omega = self._ell.omega.m_as(_units.rad / _units.s) / u.s

        coeffs = coeffs.astype(_np.float128)
        self._coeffs = _gravity_coefficients(
            coeffs=coeffs,
            gm=gm,
            r0=r0,
            lmax=lmax,
            errors=errors,
            omega=omega,
            set_degree0=False,
            copy=True,
        )

    def _reference_gravity(self, position):
        """Evaluate the shared field at the physical Cartesian point."""
        point = _Harmonic.from_cartesian(position.cartesian, ellipsoid=self._surface)
        normal = _normal_field(
            point.rlat.to_value(u.rad) * _units.rad,
            point.u_ax.to_value(u.m) * _units.m,
            field=self._ell,
        )
        return normal.gravity.m_as(_units.m / _units.s**2) * u.m / u.s**2

    def to_tide_system(self, tide_system: str):
        r"""Convert model to another tide system.

        Parameters
        ----------
        tide_system : {'zero-tide', 'non-tidal'}
            Tide system to convert the model.
            Can be 'zero-tide' or 'non-tidal'.

        Notes
        -----
        Some GGMs provide the coefficient :math:`C_{20}` in the tide-free (non-tidal)
        system (:math:`C_{20}^{NT}`); other GGMs provide it in the zero-tide
        system (:math:`C_{20}^{ZT}`). Their relationship is given by Sanchez
        et al.:

        .. math::
            C_{20}^{ZT} = C_{20}^{NT} +
            k_{20} \frac{r_0}{GM} A' \left(\frac{r_0}{a}\right)^2

        where :math:`k_{20}` is the conventional Love number (:math:`k_{20} = 0.30190`,
        see Petit and Luzum 2010), :math:`GM` is the geocentric gravitational constant,
        and :math:`r0` is the distance scaling factor used in
        the generation of the tide-free GGM. The parameters :math:`A’` and
        :math:`a` are given by Sanchez et al.

        References
        ----------
        - Sanchez, L. et al. Strategy for the realisation of the
          International Height Reference System (IHRS). J Geod 95, 33 (2021).

        """

        if tide_system not in ("zero-tide", "non-tidal"):
            raise ValueError("Not a valid `tide_system`!")
        elif self._tide_system == tide_system:
            raise ValueError(
                "Nothing to do, the model is already in the desired tide system!"
            )
        elif self._tide_system is None:
            raise ValueError("Tide system of the model is None (not specified)!")

        A = -1.9444 * u.m**2 / u.s**2
        a = _GRS80.a.m_as(_units.m) * u.m

        r0a = self._coeffs.r0 / a
        r0gm = self._coeffs.r0 / self._coeffs.gm
        corr = k20 * r0gm * A * r0a**2

        if self._tide_system == "zero-tide" and tide_system == "non-tidal":
            dc20 = -corr
            self._tide_system = "non-tidal"
        elif self._tide_system == "non-tidal" and tide_system == "zero-tide":
            dc20 = corr
            self._tide_system = "zero-tide"

        c20 = self._coeffs.coeffs[0][2][0] + dc20
        self._coeffs.set_coeffs(c20, 2, 0)

    @property
    def resolution(self):
        """Return half-wavelength of the model."""
        psi = 4 * _np.arcsin(1 / (self._coeffs.lmax + 1))
        return psi

    @property
    def _gravitational(self):
        """Return `SHGravPotential` class instance for the gravitational potential."""
        return SHGravPotential(
            coeffs=self._coeffs.coeffs,
            gm=self._coeffs.gm,
            r0=self._coeffs.r0,
            omega=None,
            copy=False,
        )

    @u.quantity_input
    def gravitational_potential(self, position) -> u.m**2 / u.s**2:
        """Return gravitational potential.

        This is the potential of the gravitational field (without the
        centrifugal potential) at the given point (h,λ,φ).
        (eqs. 1 and 108 of STR09/02)

        Parameters
        ----------
        position : ~pygeoid.geometry.Position
            Position in the Earth-Centered-Earth-Fixed frame.

        Returns
        -------
        ~pygeoid.conventions.units.Quantity
            Gravitational potential with the broadcast shape of the coordinates.

        """
        return self._gravitational.potential(position)

    @property
    def _gravity(self):
        """Return `SHGravPotential` class instance for the gravity potential."""
        return SHGravPotential(
            coeffs=self._coeffs.coeffs,
            gm=self._coeffs.gm,
            r0=self._coeffs.r0,
            omega=self._coeffs.omega,
            copy=False,
        )

    @u.quantity_input
    def gravity_potential(self, position) -> u.m**2 / u.s**2:
        """Return gravity potential.

        This is the potential of the gravity field of the Earth (including the
        centrifugal potential) at the given point (h,λ,φ).
        (eqs. 5 and 108 + 123 of STR09/02)

        Parameters
        ----------
        position : ~pygeoid.geometry.Position
            Position in the Earth-Centered-Earth-Fixed frame.

        Returns
        -------
        ~pygeoid.conventions.units.Quantity
            Gravity potential.

        """
        return self._gravity.potential(position)

    @property
    def _anomalous(self):
        """Return `SHGravPotential` class instance for anomalous potential."""
        _dc = _np.zeros_like(self._coeffs.coeffs)
        gm = self._ell.gm.m_as(_units.m**3 / _units.s**2) * u.m**3 / u.s**2
        _dc[0, 0, 0] = 1 + (gm - self._coeffs.gm) / self._coeffs.gm

        ngm = gm / self._coeffs.gm
        nr = self._ell.a.m_as(_units.m) * u.m / self._coeffs.r0

        zmax = min(5, self._coeffs.lmax // 2)
        for i in range(1, zmax + 1):
            _dc[0, 2 * i, 0] += (
                ngm
                * _np.power(nr, 2 * i)
                * -self._ell.zonal(2 * i)
                / _np.sqrt(4 * i + 1)
            )

        return SHGravPotential(
            self._coeffs.coeffs - _dc,
            gm=self._coeffs.gm,
            r0=self._coeffs.r0,
            omega=None,
        )

    @u.quantity_input
    def anomalous_potential(self, position) -> u.m**2 / u.s**2:
        """Return the model potential less the normal gravitational potential.

        The reference field includes the monopole and even zonal terms
        through the smaller of degree ten and the model maximum degree.
        Both fields use the model gravitational parameter and reference
        radius when subtracting their fully normalised coefficients.

        Parameters
        ----------
        position : ~pygeoid.geometry.Position
            Position in the Earth-Centered-Earth-Fixed frame.

        Returns
        -------
        ~pygeoid.conventions.units.Quantity
            Anomalous potential.

        """
        return self._anomalous.potential(position)

    @u.quantity_input
    def gravitation(self, position) -> u.m / u.s**2:
        """Return gradient vector.

        Gravitation is the magnitude of the gravitational vector (gradient of
        the attraction potential without centrifugal potential) at the given
        point (h,λ,φ) (eq. 122 of STR09/02).

        Parameters
        ----------
        position : ~pygeoid.geometry.Position
            Position in the Earth-Centered-Earth-Fixed frame.

        Returns
        -------
        ~pygeoid.conventions.units.Quantity
            Gravitation.
        """
        return self._gravitational.gradient(position)

    @u.quantity_input
    def gravity(self, position) -> u.m / u.s**2:
        """Return gravity value.

        Gravity is the magnitude of the gravity vector (gradient of the gravity
        potential which includes the centrifugal potential) at the given point
        (h,λ,φ) (eqs. 7 and 121 − 124 of STR09/02).

        Parameters
        ----------
        position : ~pygeoid.geometry.Position
            Position in the Earth-Centered-Earth-Fixed frame.

        Returns
        -------
        ~pygeoid.conventions.units.Quantity
            Gravity.
        """
        return self._gravity.gradient(position)

    @u.quantity_input
    def gravity_disturbance(self, position) -> u.mGal:
        """Return gravity disturbance.

        The gravity disturbance is defined as the magnitude of the gradient of
        the gravity potential at a given point minus the magnitude
        of the gradient of the normal potential at the same point
        (eqs. 29, 87 and 121 − 124 of STR09/02).

        If you pass position based on the physical height instead of geodetic
        height, then the gravity anomaly will be returned, not gravity
        disturbance.

        Parameters
        ----------
        position : ~pygeoid.geometry.Position
            Position in the Earth-Centered-Earth-Fixed frame.

        Returns
        -------
        ~pygeoid.conventions.units.Quantity
            Gravity disturbance.
        """
        g = self._gravity.gradient(position)

        gamma = self._reference_gravity(position)

        return g - gamma

    @u.quantity_input
    def gravity_disturbance_sa(self, position) -> u.mGal:
        """Return gravity disturbance in spherical approximation.

        Spherical approximation of the gravity disturbance means that the real
        gradient (direction of the plumbline) is replaced by it’s radial
        component.

        (eqs. 92 and 125 of STR09/02)

        Parameters
        ----------
        position : ~pygeoid.geometry.Position
            Position in the Earth-Centered-Earth-Fixed frame.

        Returns
        -------
        ~pygeoid.conventions.units.Quantity
            Gravity disturbance in spherical approximation.
        """

        return -self._anomalous.r_derivative(position)

    @u.quantity_input
    def gravity_anomaly_sa(self, position) -> u.mGal:
        """Return (Molodensky) gravity anomaly in spherical approximation.

        The gravity anomaly calculated by spherical approximation (eqs. 100 or
        104 and 126 of STR09/02).

        Spherical approximation of the gravity anomaly means that the real
        gradient (direction of the plumbline) is replaced by it’s radial
        component.

        Parameters
        ----------
        position : ~pygeoid.geometry.Position
            Position in the Earth-Centered-Earth-Fixed frame.

        Returns
        -------
        ~pygeoid.conventions.units.Quantity
            Gravity anomaly.
        """
        sph = position.represent_as("spherical")

        coeffs = self._anomalous._coeffs.coeffs
        lmax = self._anomalous._coeffs.lmax
        lat, lon, degrees, x, q = _expand.common_precompute(
            sph.lat, sph.lon, sph.radius, self._coeffs.r0, lmax
        )

        args = (
            _expand.in_coeff_gravity_anomaly,
            _expand.sum_potential,
            coeffs,
        )

        values = _expand.expand_parallel(x, q, lon, degrees, *args).reshape(lat.shape)

        ri = 1 / sph.radius
        out = self._coeffs.gm * ri**2 * values

        return out

    @u.quantity_input
    def height_anomaly_ell(self, position, ref_pot: u.m**2 / u.s**2 = None) -> u.m:
        """Return height anomaly above the ellipsoid.

        The so called "height anomaly" is an approximation of the geoid
        according to Molodensky's theory. It is equal to the geoid over sea.
        Here the generalised height anomaly at the given point (h,λ,φ)
        is approximated by Bruns’ formula:
        disturbance_potential(h,λ,φ) / normal_gravity(h,φ)
        (eq. 78 and 118 of STR09/02)

        Parameters
        ----------
        position : ~pygeoid.geometry.Position
            Position in the Earth-Centered-Earth-Fixed frame.
        ref_pot : ~pygeoid.conventions.units.Quantity
            Reference potential value W0 for the zero degree term. Defaut is
            `None` (zero degree term is not considered).

        Returns
        -------
        ~pygeoid.conventions.units.Quantity
            Height anomaly with the broadcast shape of the coordinates.
        """

        apot = self._anomalous.potential(position)

        gamma = self._reference_gravity(position)

        zeta = apot / gamma

        if ref_pot is not None:
            unit = _units.m**2 / _units.s**2
            surface = self._ell.surface_potential.m_as(unit) * u.m**2 / u.s**2
            zeta -= (ref_pot - surface) / gamma

        return zeta

    @u.quantity_input
    def vertical_deflection_abs(self, position) -> u.arcsec:
        """Return gravimetric deflection of the vertical (DoV).

        This is the magnitude of the gravimetric deflection of the vertical.
        It is the angle between the vector of gravity and the vector of normal gravity
        both at the same point (h,λ,φ).

        Parameters
        ----------
        position : ~pygeoid.geometry.Position
            Position in the Earth-Centered-Earth-Fixed frame.

        Returns
        -------
        ~pygeoid.conventions.units.Quantity
            Deflection of the vertical.

        Notes
        -----
        The gravimetric vertical deflection computed in ellipsoidal
        approximation by using small correction to the
        spherical approximation (see Jekeli, eq. 26-28).

        References
        ----------
        - Jekeli, C. An analysis of vertical deflections derived
          from high-degree spherical harmonic models.
          Journal of Geodesy 73, 10-22 (1999).

        """

        dapot_lat = self._anomalous._derivative(position, "lat")
        dapot_lon = self._anomalous._derivative(position, "lon")
        dapot_rad = self._anomalous._derivative(position, "r")

        geod = _Geodetic.from_cartesian(position.cartesian, ellipsoid=self._surface)
        sph = position.represent_as("spherical")

        gamma = self._reference_gravity(position)

        denom_eta = gamma * sph.radius * _np.cos(sph.lat)
        eta = -(dapot_lon / denom_eta) * u.rad

        nu = geod.lat - sph.lat
        cnu = _np.cos(nu)
        snu = _np.sin(nu)

        xi = -(cnu * dapot_lat / sph.radius - snu * dapot_rad) / gamma * u.rad

        return _np.sqrt(eta**2 + xi**2)

    @u.quantity_input
    def vertical_deflection_ew(self, position) -> u.arcsec:
        """Return east-west component of the DoV.

        This is the east-west component of the gravimetric deflection of the vertical.
        It is the east-west component of the angle between the vector of gravity and
        the vector of normal gravity both at the same point (h,λ,φ).

        Parameters
        ----------
        position : ~pygeoid.geometry.Position
            Position in the Earth-Centered-Earth-Fixed frame.

        Returns
        -------
        ~pygeoid.conventions.units.Quantity
            East-west component of the DoV.

        Notes
        -----
        The gravimetric vertical deflection computed in ellipsoidal
        approximation by using small correction to the
        spherical approximation (see Jekeli, eq. 26-28).

        References
        ----------
        - Jekeli, C. An analysis of vertical deflections derived
          from high-degree spherical harmonic models.
          Journal of Geodesy 73, 10-22 (1999).

        """

        dapot_lon = self._anomalous._derivative(position, "lon")

        sph = position.represent_as("spherical")

        gamma = self._reference_gravity(position)

        denom = gamma * sph.radius * _np.cos(sph.lat)
        eta = (-dapot_lon / denom) * u.rad

        return eta

    @u.quantity_input
    def vertical_deflection_ns(self, position) -> u.arcsec:
        """Return north-south component of the DoV.

        This is the north-south component of the gravimetric deflection of the vertical.
        It is the north-south component of the angle between the vector of gravity and
        the vector of normal gravity both at the same point (h,λ,φ).

        Parameters
        ----------
        position : ~pygeoid.geometry.Position
            Position in the Earth-Centered-Earth-Fixed frame.

        Returns
        -------
        ~pygeoid.conventions.units.Quantity
            North-south component of the DoV.

        Notes
        ----
        The gravimetric vertical deflection computed in ellipsoidal
        approximation by using small correction to the
        spherical approximation (see Jekeli, eq. 26-28).

        References
        ----------
        - Jekeli, C. An analysis of vertical deflections derived
          from high-degree spherical harmonic models.
          Journal of Geodesy 73, 10-22 (1999).

        """

        dapot_lat = self._anomalous._derivative(position, "lat")
        dapot_rad = self._anomalous._derivative(position, "r")

        geod = _Geodetic.from_cartesian(position.cartesian, ellipsoid=self._surface)
        sph = position.represent_as("spherical")

        gamma = self._reference_gravity(position)

        nu = geod.lat - sph.lat
        cnu = _np.cos(nu)
        snu = _np.sin(nu)

        xi = -(cnu * dapot_lat / sph.radius - snu * dapot_rad) / gamma * u.rad

        return xi


class SHGravPotential(_PotentialBase):
    """Evaluate fully normalised gravitational potential coefficients.

    Requires the ``pygeoid[harmonics]`` extra.

    The degree-zero coefficient is explicit. Use C00 = 1 for the monopole
    GM/r or C00 = 0 for a residual expansion without that contribution.
    """

    @u.quantity_input
    def __init__(
        self,
        coeffs: u.dimensionless_unscaled,
        gm: u.m**3 / u.s**2,
        r0: u.m,
        omega: 1 / u.s = None,
        errors: bool = None,
        lmax: int = None,
        copy: bool = False,
    ):

        self._coeffs = _gravity_coefficients(
            coeffs=coeffs,
            gm=gm,
            r0=r0,
            lmax=lmax,
            errors=errors,
            omega=omega,
            set_degree0=False,
            copy=True,
        )

        if self._coeffs.omega is not None:
            self.centrifugal = _Centrifugal(omega=self._coeffs.omega)

    @u.quantity_input
    def _potential(self, position) -> u.m**2 / u.s**2:
        """Return potential value.

        Parameters
        ----------
        position : ~pygeoid.geometry.Position
            Position in the Earth-Centered-Earth-Fixed frame.

        Returns
        -------
        ~pygeoid.conventions.units.Quantity
            Potential.
        """

        sph = position.represent_as("spherical")

        lat, lon, degrees, x, q = _expand.common_precompute(
            sph.lat, sph.lon, sph.radius, self._coeffs.r0, self._coeffs.lmax
        )
        args = (
            _expand.in_coeff_potential,
            _expand.sum_potential,
            self._coeffs.coeffs,
        )

        values = _expand.expand_parallel(x, q, lon, degrees, *args).reshape(lat.shape)

        ri = 1 / sph.radius

        out = self._coeffs.gm * ri * values

        if self._coeffs.omega is not None:
            out += self.centrifugal.potential(position)

        return out

    def _derivative(self, position, variable):
        sph = position.represent_as("spherical")
        lat, lon, degrees, x, q = _expand.common_precompute(
            sph.lat, sph.lon, sph.radius, self._coeffs.r0, self._coeffs.lmax
        )
        ri = 1 / sph.radius

        if variable in ("lat", "latitude"):
            args = (
                _expand.in_coeff_lat_derivative,
                _expand.sum_lat_derivative,
                self._coeffs.coeffs,
            )
            factor = self._coeffs.gm * ri * _np.cos(lat)
        elif variable in ("lon", "longitude", "long"):
            m_coeff = _np.tile(degrees, (self._coeffs.lmax + 1, 1))
            args = (
                _expand.in_coeff_lon_derivative,
                _expand.sum_lon_derivative,
                m_coeff,
                self._coeffs.coeffs,
            )
            factor = -self._coeffs.gm * ri
        elif variable in ("distance", "radius", "r", "radial"):
            args = (
                _expand.in_coeff_r_derivative,
                _expand.sum_potential,
                self._coeffs.coeffs,
            )
            factor = -self._coeffs.gm * ri**2

        values = _expand.expand_parallel(x, q, lon, degrees, *args).reshape(lat.shape)
        out = factor * values

        return out

    @u.quantity_input
    def r_derivative(self, position) -> u.m / u.s**2:
        """Return radial derivative of the potential.

        Parameters
        ----------
        position : ~pygeoid.geometry.Position
            Position in the Earth-Centered-Earth-Fixed frame.

        Returns
        -------
        ~pygeoid.conventions.units.Quantity
            Radial derivative.
        """
        out = self._derivative(position, "radius")
        if self._coeffs.omega is not None:
            out += self.centrifugal.differential(
                position, SphericalDifferential
            ).d_distance
        return out

    @u.quantity_input
    def lat_derivative(self, position):
        """Return latitudinal derivative of the potential.

        Parameters
        ----------
        position : ~pygeoid.geometry.Position
            Position in the Earth-Centered-Earth-Fixed frame.

        Returns
        -------
        ~pygeoid.conventions.units.Quantity
            Latitudinal derivative.
        """
        out = self._derivative(position, "lat")
        if self._coeffs.omega is not None:
            centr_d_lat = self.centrifugal.differential(
                position, SphericalDifferential
            ).d_lat
            out += centr_d_lat * position.spherical.radius**2 / u.rad
        return out

    @u.quantity_input
    def lon_derivative(self, position):
        """Return longitudinal derivative of the potential.

        Parameters
        ----------
        position : ~pygeoid.geometry.Position
            Position in the Earth-Centered-Earth-Fixed frame.

        Returns
        -------
        ~pygeoid.conventions.units.Quantity
            Longitudinal derivative.
        """
        out = self._derivative(position, "lon")
        if self._coeffs.omega is not None:
            centr_d_lon = self.centrifugal.differential(
                position, SphericalDifferential
            ).d_lon
            scale = (
                u.rad
                / (position.spherical.radius * _np.cos(position.spherical.lat)) ** 2
            )
            out += centr_d_lon / scale

        return out

    def _differential(self, position, *args, **kwargs):
        sph = position.represent_as("spherical")

        lat, lon, degrees, x, q = _expand.common_precompute(
            sph.lat, sph.lon, sph.radius, self._coeffs.r0, self._coeffs.lmax
        )

        m_coeff = _np.tile(degrees, (self._coeffs.lmax + 1, 1))
        args = (
            _expand.in_coeff_gradient,
            _expand.sum_gradient,
            m_coeff,
            self._coeffs.coeffs,
        )

        values = _expand.expand_parallel(x, q, lon, degrees, *args).reshape(
            lat.shape + (3,)
        )

        ri = 1 / sph.radius
        gmri = self._coeffs.gm * ri
        clat = _np.cos(lat)

        lat_d = gmri * clat * values[..., 0]
        lon_d = -gmri * values[..., 1]
        rad_d = -self._coeffs.gm * ri**2 * values[..., 2]

        out = SphericalDifferential(
            d_lon=lon_d / (sph.radius * _np.cos(sph.lat)) ** 2 * u.rad,
            d_lat=lat_d / sph.radius**2 * u.rad,
            d_distance=rad_d,
        )

        if self._coeffs.omega is not None:
            out += self.centrifugal.differential(position, SphericalDifferential)

        return out
