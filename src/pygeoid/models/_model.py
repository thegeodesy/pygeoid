"""Coefficient models and their declared reference conventions."""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from decimal import Context, Decimal, localcontext
from numbers import Integral
from types import MappingProxyType

import numpy as np
from thegeodesy import u
from thegeodesy.conventions import tide_system
from thegeodesy.metrology import magnitude_in
from thegeodesy.numerics import Harmonics, harmonic_index, harmonic_size


def _label(name):
    if not isinstance(name, str) or not name.strip() or name.strip() != name:
        raise ValueError("Expected a non-empty model declaration")


def _constant(value, unit):
    x = np.asarray(magnitude_in(value, unit))
    if (
        x.ndim
        or x.dtype.kind not in "fiu"
        or np.ma.is_masked(value.magnitude)
        or not np.isfinite(float(x))
        or float(x) <= 0
    ):
        raise ValueError("Expected a finite positive scalar model constant")
    return float(x) * unit


@dataclass(frozen=True, slots=True)
class ModelSource:
    """Identify the original coefficient file and any decoding assumptions.

    Parameters
    ----------
    file : str
        Source file name or edition identifier.
    sha256 : str
        Lower-case digest of the original file, including the container
        when the source is an archive.
    member : str, optional
        Exact selected member name inside the archive.
    notes : tuple of str, optional
        Declared conventions, omissions and assumptions made on input.
    """

    file: str
    sha256: str
    member: str | None = None
    notes: tuple[str, ...] = ()

    def __post_init__(self):
        _label(self.file)
        if self.member is not None:
            _label(self.member)
        if (
            not isinstance(self.sha256, str)
            or len(self.sha256) != 64
            or any(c not in "0123456789abcdef" for c in self.sha256)
        ):
            raise ValueError("Invalid SHA-256 digest")
        if not isinstance(self.notes, tuple):
            raise TypeError("Expected a tuple of source notes")
        for note in self.notes:
            _label(note)


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class GravityModel:
    """Represent a static external gravity field in its published convention.

    Parameters
    ----------
    name, body : str
        Model edition and central body. No body is inferred from GM.
    coefficients : thegeodesy.numerics.Harmonics
        Dimensionless 4 pi normalised, phase-free real coefficients.
        C00 is explicit. No normal field or monopole is added.
    gm, radius : pint.Quantity
        Positive scalar gravitational parameter (m³/s²) and expansion
        radius (m). These define the field scale, not a reference ellipsoid.
    tide_system : str or None
        Permanent tide convention. Use None if unknown. Normalising the
        spelling leaves the coefficients unchanged.
    frame : str, optional
        Body-fixed frame realisation, if supplied.
    errors : mapping of str to Harmonics, optional
        Formal or calibrated standard errors in the coefficient basis,
        keyed by 'formal' or 'calibrated'. Absent errors are unknown.
        No independence assumption or covariance is inferred.
    source : ModelSource, optional
        Identity and assumptions for a decoded file.
    first_degree : int, optional
        Lowest included degree, default 0. Lower terms must vanish.

    Examples
    --------
    >>> from pygeoid import u
    >>> from pygeoid.models import GravityModel
    >>> from thegeodesy.numerics import Harmonics
    >>> model = GravityModel(name="Test", body="Moon", gm=4.9e12*u.m**3/u.s**2,
    ...     radius=1738*u.km, tide_system=None,
    ...     coefficients=Harmonics([1,0,0], [0,0,0]))
    >>> model.select(max_degree=0).coefficients.cosine.tolist()
    [1.0]
    """

    name: str
    body: str
    coefficients: Harmonics
    gm: u.Quantity
    radius: u.Quantity
    tide_system: str | None
    frame: str | None = None
    errors: Mapping[str, Harmonics] = field(default_factory=dict)
    source: ModelSource | None = None
    first_degree: int = 0

    def __post_init__(self):
        _label(self.name)
        _label(self.body)
        if self.frame is not None:
            _label(self.frame)
        if self.source is not None and not isinstance(self.source, ModelSource):
            raise TypeError("Expected ModelSource")
        if not isinstance(self.coefficients, Harmonics):
            raise TypeError("Expected Harmonics")
        if self.tide_system is not None:
            object.__setattr__(self, "tide_system", tide_system(self.tide_system))
        object.__setattr__(self, "gm", _constant(self.gm, u.m**3 / u.s**2))
        object.__setattr__(self, "radius", _constant(self.radius, u.m))
        _range(self.first_degree, self.degree, 0, self.degree)
        if not isinstance(self.errors, Mapping) or set(self.errors) - {
            "formal",
            "calibrated",
        }:
            raise ValueError("Expected formal or calibrated errors")
        for errors in self.errors.values():
            if not isinstance(errors, Harmonics) or errors.degree != self.degree:
                raise ValueError("Coefficient errors must cover the same degrees")
            if (errors.cosine < 0).any() or (errors.sine < 0).any():
                raise ValueError("Negative coefficient standard error")
        start = harmonic_size(int(self.first_degree) - 1) if self.first_degree else 0
        for series in (self.coefficients, *self.errors.values()):
            if series.cosine[:start].any() or series.sine[:start].any():
                raise ValueError("Non-zero terms below first degree")
        object.__setattr__(self, "errors", MappingProxyType(dict(self.errors)))

    @property
    def degree(self):
        """Highest retained degree, including any trailing zeros."""
        return self.coefficients.degree

    def degree_spectrum(self, *, evaluation_radius=None):
        r"""Compute the power and root mean square amplitude of each degree.

        Parameters
        ----------
        evaluation_radius : pint.Quantity, optional
            Scalar evaluation radius in metres or equivalent, at least the
            model radius. Omit it for dimensionless results only.

        Returns
        -------
        NamedTuple
            Read-only vectors ordered from the first retained degree to
            the last. Fields are degree, dimensionless power and amplitude,
            potential RMS in m²/s² and radial acceleration RMS in m/s².
            The last two fields are None when evaluation_radius is absent.

        Raises
        ------
        ValueError
            If the radius is invalid or a power or transfer does not fit
            in binary64.

        Notes
        -----
        For real fully normalised harmonics the mean square over a
        sphere is the sum of the squared coefficients. At degree n the
        amplitude is the square root of this sum. For expansion radius R
        and evaluation radius r, the potential amplitude is multiplied
        by :math:`(GM/r)(R/r)^n`. The radial derivative introduces a
        further factor :math:`(n+1)/r` in the amplitude.

        Examples
        --------
        >>> from pygeoid import u
        >>> from pygeoid.models import GlobalGravityModel
        >>> from thegeodesy.numerics import Harmonics
        >>> m = GlobalGravityModel(
        ...     name="Synthetic", body="Earth", tide_system="zero-tide",
        ...     gm=10*u.m**3/u.s**2, radius=2*u.m,
        ...     coefficients=Harmonics([1, 0, 3], [0, 0, 4]))
        >>> m.degree_spectrum().power.tolist()
        [1.0, 25.0]
        """
        from ._difference_spectrum import _model_spectrum

        return _model_spectrum(self, evaluation_radius)

    def difference_spectrum(
        self,
        other,
        *,
        min_degree,
        max_degree,
        gm,
        radius,
        complete,
        evaluation_radius=None,
    ):
        """Compare complete fields on explicit common constants and band.

        Parameters
        ----------
        other : GravityModel
            Model of the same body with a matching known frame and tide system.
        min_degree, max_degree : int
            Inclusive common band.
        gm, radius : pint.Quantity
            Common gravitational parameter (m³/s²) and expansion radius
            (m), or equivalent units. Both are positive scalars.
        complete : tuple of bool
            Supply (True, True) to confirm complete support for both
            models. Declared omissions prevent this comparison.
        evaluation_radius : pint.Quantity, optional
            Scalar radius in metres or equivalent, at least the common
            radius. Omit it for dimensionless results only.

        Returns
        -------
        NamedTuple
            Read-only vectors in increasing degree order. The degree
            labels, signed cross power, difference power and correlation
            are dimensionless. The optional potential (m²/s²) and radial
            acceleration (m/s²) amplitudes are None without a radius.

        Raises
        ------
        ValueError
            If either field lacks the band or required conventions, the
            radii are invalid or a result is unrepresentable.

        Notes
        -----
        After rescaling, cross power is the dot product of the two real
        coefficient rows. Correlation divides this product by both row
        norms and is NaN if either norm vanishes. Difference power is
        the squared norm of the row difference. The physical amplitudes
        apply to the difference field as in degree_spectrum.

        Examples
        --------
        >>> from pygeoid import u
        >>> from pygeoid.models import GlobalGravityModel
        >>> from thegeodesy.numerics import Harmonics
        >>> m = GlobalGravityModel(
        ...     name="Synthetic", body="Earth", frame="F", tide_system="zero-tide",
        ...     gm=10*u.m**3/u.s**2, radius=2*u.m,
        ...     coefficients=Harmonics([1], [0]))
        >>> s = m.difference_spectrum(m, min_degree=0, max_degree=0,
        ...     gm=m.gm, radius=m.radius, complete=(True, True))
        >>> s.difference.tolist(), s.correlation.tolist()
        ([0.0], [1.0])
        """
        from ._difference_spectrum import _difference_spectrum

        return _difference_spectrum(
            self,
            other,
            min_degree=min_degree,
            max_degree=max_degree,
            gm=gm,
            radius=radius,
            complete=complete,
            evaluation_radius=evaluation_radius,
        )

    def evaluate_sites(
        self, sites, *, tide_system, mask, pole_longitudes, omega=None, block_size=64
    ):
        """Evaluate gravity at explicitly labelled geodetic sites.

        Parameters
        ----------
        sites : thegeodesy.fields.FieldSites
            Ordered positions with a known body, frame and epoch. Use
            ellipsoidal heights when constructing the positions. Repeated
            locations may have distinct evaluation identities.
        tide_system : str
            Known permanent tide convention, matching the model exactly.
        mask : array-like of bool
            One flag per evaluation identity. True excludes a row from
            active results without removing its position or nominal value.
        pole_longitudes : mapping of str to pint.Quantity
            Meridian within ±180° for each polar evaluation identity only.
        omega : pint.Quantity or thegeodesy.metrology.Quantity, optional
            Non-negative angular speed about the body-fixed z axis in
            radians per second or equivalent. None omits rotation.
        block_size : int, optional
            Maximum harmonic evaluation block size, default 64.

        Returns
        -------
        NamedTuple
            Model, sites, labelled gravitational_potential (m²/s²) and
            gravitational_acceleration, centrifugal_acceleration and
            total_acceleration (m/s²) in geodetic north, east, down order.
            The same IDs and mask apply to every component. The result
            retains pole_longitudes in radians and omega in rad/s or None.

        Raises
        ------
        ValueError
            For mismatched conventions, invalid masks, meridians, rotation
            or undefined acceleration magnitude.

        Notes
        -----
        The supplied body and frame must match the model. There is no
        tide, frame, epoch, normal-field or height conversion. The
        finite external series is evaluated at the supplied position;
        continuation below the expansion radius may amplify errors.
        Signed first-order site and angular speed responses include local
        axis rotation. The coefficient model is held fixed. Marginal
        coefficient errors supply no joint covariance.

        Examples
        --------
        >>> from pygeoid.models import GlobalGravityModel
        >>> from thegeodesy import u
        >>> from thegeodesy.numerics import Harmonics
        >>> from thegeodesy.fields import FieldSites
        >>> from thegeodesy.geometry import Ellipsoid, paired_sites
        >>> from thegeodesy.referencing import Epoch
        >>> model = GlobalGravityModel(
        ...     name="Sphere", body="Earth", frame="F", tide_system="zero-tide",
        ...     gm=4*u.m**3/u.s**2, radius=2*u.m,
        ...     coefficients=Harmonics([1], [0]))
        >>> point = paired_sites(
        ...     ["station"], [0]*u.deg, [0]*u.deg, [0]*u.m,
        ...     ellipsoid=Ellipsoid("Sphere", "Earth", 2*u.m, 0),
        ...     frame="F", epoch=Epoch(2451545, scale="tt"))
        >>> result = model.evaluate_sites(
        ...     FieldSites({"visit": point[0]}), tide_system="zero-tide",
        ...     mask=[False], pole_longitudes={})
        >>> result.ids
        ('visit',)
        >>> result.gravitational_potential.values.nominal.magnitude.tolist()
        [2.0]
        >>> result.total_acceleration.components[2].values.nominal.magnitude.tolist()
        [1.0]
        """
        from ._site_observables import _evaluate_sites

        return _evaluate_sites(
            self,
            sites,
            omega=omega,
            tide_system=tide_system,
            mask=mask,
            pole_longitudes=pole_longitudes,
            block_size=block_size,
        )

    def height_anomaly_sites(
        self,
        sites,
        *,
        reference,
        at_zero,
        include_zero_degree,
        include_datum,
        datum,
        w0,
        mask,
        pole_longitudes,
        normal=None,
        normal_gravity=None,
        block_size=64,
    ):
        """Evaluate the linear Bruns height anomaly at labelled sites.

        Parameters
        ----------
        sites : thegeodesy.fields.FieldSites
            Dated positions in the declared reference ellipsoid and frame.
        reference : GravityReference
            Explicit normal field, epoch, tide system and datum. Use its
            rotation for the model and normal fields.
        at_zero : bool
            False evaluates both potentials and normal gravity at the
            supplied ellipsoidal height; True evaluates both at zero
            height at the same geodetic latitude and longitude.
        include_zero_degree, include_datum : bool
            Explicit policies for the physical residual monopole and
            separate reference potential offset U0-W0, respectively.
            Degree-zero support must be complete, even when excluded.
        datum : str
            Common declared datum, matching the reference.
        w0 : pint.Quantity, Quantity or None
            Target potential in m²/s², supplied exactly when including the
            datum contribution.
        mask, pole_longitudes, block_size
            As in evaluate_sites.
        normal, normal_gravity : ScalarSamples, optional
            Caller-evidenced normal gravity potential (m²/s²) and positive
            magnitude (m/s²) at exactly the effective dated positions.
            Supplied samples may have signed common uncertainty sources
            and independent masks. Otherwise evaluate the closed normal
            field; uncertain positions require supplied normal potential.

        Returns
        -------
        NamedTuple
            Original sites, height choice, residual and effective heights,
            labelled normal gravity and separate disturbing, datum and
            total height anomalies in metres. All height channels retain
            the union of the residual and normal-gravity masks and signed
            first-order responses.

        Notes
        -----
        Barthelmes (STR09/02), equations (78) and (79): T(h)/gamma(h)
        and T(0)/gamma(0), respectively. The separate optional datum
        contribution uses the same denominator. This is a first-order
        external-field approximation, not a terrain-corrected geoid or
        an iterated telluroid solution. Continuation to the ellipsoid
        can be inappropriate inside masses. No height datum conversion,
        deflection, or inference of missing degrees is performed.

        References
        ----------
        Barthelmes, F. (2009), Definition of Functionals of the Geopotential
        and Their Calculation from Spherical Harmonic Models,
        GFZ STR09/02, doi:10.2312/GFZ.b103-09026.

        Examples
        --------
        >>> from thegeodesy.geometry import Ellipsoid, paired_sites
        >>> from thegeodesy.fields import FieldSites
        >>> from thegeodesy.gravity import LevelEllipsoid
        >>> from thegeodesy.referencing import Epoch
        >>> from pygeoid.models import GlobalGravityModel, GravityReference
        >>> e = Ellipsoid("S", "Earth", 2*u.m, 0)
        >>> t = Epoch(2451545, scale="tt")
        >>> field = LevelEllipsoid(e, 4*u.m**3/u.s**2, 0*u.rad/u.s)
        >>> ref = GravityReference(
        ...     field, radius=2*u.m, u0=2*u.m**2/u.s**2, epoch=t,
        ...     tide_system="zero-tide", datum="D", provenance="synthetic")
        >>> model = GlobalGravityModel(
        ...     name="S", body="Earth", frame="F", tide_system="zero-tide",
        ...     gm=6*u.m**3/u.s**2, radius=2*u.m, coefficients=Harmonics([1],[0]))
        >>> p = paired_sites(["p"], [0]*u.deg, [0]*u.deg, [2]*u.m,
        ...     ellipsoid=e, frame="F", epoch=t)
        >>> sites = FieldSites({"visit": p[0]})
        >>> kw = dict(reference=ref, include_zero_degree=True, include_datum=False,
        ...           datum="D", w0=None, mask=[False], pole_longitudes={})
        >>> h = model.height_anomaly_sites(sites, at_zero=False, **kw)
        >>> h.total.values.nominal.magnitude.tolist()
        [2.0]
        >>> h = model.height_anomaly_sites(sites, at_zero=True, **kw)
        >>> h.total.values.nominal.magnitude.tolist()
        [1.0]
        """
        from ._point_heights import _point_heights

        return _point_heights(
            self,
            sites,
            reference=reference,
            at_zero=at_zero,
            include_zero_degree=include_zero_degree,
            include_datum=include_datum,
            datum=datum,
            w0=w0,
            mask=mask,
            pole_longitudes=pole_longitudes,
            normal=normal,
            normal_gravity=normal_gravity,
            block_size=block_size,
        )

    def evaluate_grid(
        self,
        latitude,
        longitude,
        height,
        *,
        ellipsoid,
        frame,
        epoch,
        tide_system,
        mask,
        omega=None,
        block_size=64,
        opt_in=False,
    ):
        """Evaluate gravity on explicit rectangular geodetic axes.

        Parameters
        ----------
        latitude, longitude : pint.Quantity
            One-dimensional geodetic latitude and east longitude axes.
            Supplied order and any duplicated seam are retained.
        height : pint.Quantity
            Scalar or latitude-by-longitude ellipsoidal height.
        ellipsoid : thegeodesy.geometry.Ellipsoid
            Explicit reference geometry, independent of the model radius.
        frame, tide_system : str
            Body-fixed frame and permanent tide convention of the model.
        epoch : thegeodesy.referencing.Epoch
            Scalar observation epoch; no epoch conversion is performed.
        mask : array-like of bool
            Latitude-by-longitude omission flags; nominal values remain.
        omega : pint.Quantity or thegeodesy.metrology.Quantity, optional
            Angular speed about the polar axis. None omits rotation.
        block_size : int, optional
            Maximum paired nodes per block.
        opt_in : bool, optional
            Permit the released ring kernel for a complete regular circle
            with scalar height, no masks and a supported release. Otherwise
            use the paired kernel. Default False.

        Returns
        -------
        NamedTuple
            Axes, node IDs (row-major strings), effective heights, geometry,
            frame, epoch, tide convention, mask, spin, sampling route,
            gravitational potential in m²/s² and gravitational, centrifugal
            and total acceleration as NED component tuples in m/s². Each
            channel exposes a rectangular nominal view and its row-major
            measured Quantity vector as values.

        Notes
        -----
        At exact poles the supplied longitude defines the local meridian.
        Underresolved circles are evaluations, not inversions; no truncation
        to a sampling Nyquist degree is performed.

        Examples
        --------
        >>> from thegeodesy import u
        >>> from thegeodesy.geometry import Ellipsoid
        >>> from thegeodesy.numerics import Harmonics
        >>> from thegeodesy.referencing import Epoch
        >>> from pygeoid.models import GlobalGravityModel
        >>> m = GlobalGravityModel(
        ...     name="Sphere", body="Earth", frame="F", tide_system="zero-tide",
        ...     gm=4*u.m**3/u.s**2, radius=2*u.m,
        ...     coefficients=Harmonics([1], [0]))
        >>> g = m.evaluate_grid(
        ...     [0]*u.deg, [0,180]*u.deg, 0*u.m,
        ...     ellipsoid=Ellipsoid("Sphere","Earth",2*u.m,0),
        ...     frame="F", epoch=Epoch(2451545,scale="tt"),
        ...     tide_system="zero-tide", mask=[[False,False]])
        >>> g.gravitational_potential.nominal.m_as(u.m**2/u.s**2).tolist()
        [[2.0, 2.0]]
        """
        from ._model_grid import _evaluate_grid

        return _evaluate_grid(
            self,
            latitude,
            longitude,
            height,
            ellipsoid=ellipsoid,
            frame=frame,
            epoch=epoch,
            tide_system=tide_system,
            mask=mask,
            omega=omega,
            block_size=block_size,
            opt_in=opt_in,
        )

    @classmethod
    def from_file(cls, path, *, format=None, member=None, frame=None, zero_degrees=()):
        """Load a static Earth gravity model by inspecting the local file.

        Parameters
        ----------
        path : path-like
            Local coefficient file or ZIP archive, with any suffix.
        format : str, optional
            Detect the format from the first MiB of content by default.
            The only supported format is 'icgem'.
        member : str, optional
            Exact ZIP member name. An archive with a single file may
            omit this argument.
        frame : str, optional
            Body-fixed frame supplied by the caller.
        zero_degrees : iterable of int, optional
            Entirely absent positive degrees to fill with zeros. The
            default requires complete support, including C00. Explicitly
            unnormalised fields require all degrees to be present.

        Returns
        -------
        GlobalGravityModel
            Fully normalised coefficients, GM in m³/s² and radius in
            metres, retaining file identity and any omission notes.

        Raises
        ------
        ValueError
            For ambiguous selection, unsupported or incomplete data,
            or exceeded size limits. The static ICGEM profile supports
            degrees through 2190.
        NotImplementedError
            If scaled conversion is unavailable for an unnormalised file.

        Notes
        -----
        For an explicit ``norm unnormalized`` declaration, conversion requires
        thegeodesy 0.0.22 or later and assumes real geodetic harmonics without
        the Condon–Shortley phase. The same scale applies to each standard
        error. The conversion limits the record index to 32 MiB, retained
        records to an estimated 128 MiB and packed arrays to an estimated
        256 MiB. A file can exceed these limits below degree 2190.

        See Also
        --------
        pygeoid.io.read_icgem : Explicit reader with full profile limits.

        Examples
        --------
        >>> from pathlib import Path
        >>> from tempfile import TemporaryDirectory
        >>> from pygeoid.models import GlobalGravityModel
        >>> lines = ["modelname Small", "product_type gravity_field",
        ...          "earth_gravity_constant 3.986e14", "radius 6378137",
        ...          "max_degree 0", "errors no", "end_of_head", "gfc 0 0 1 0"]
        >>> with TemporaryDirectory() as directory:
        ...     path = Path(directory) / "small"
        ...     _ = path.write_text(chr(10).join(lines))
        ...     model = GlobalGravityModel.from_file(path)
        >>> model.coefficients.cosine.tolist()
        [1.0]
        """
        from pygeoid._model_files import _from_file

        return _from_file(
            path, format=format, member=member, frame=frame, zero_degrees=zero_degrees
        )

    def to_file(self, path, *, format=None, member=None, overwrite=False):
        """Write a complete static Earth model to a local file.

        Parameters
        ----------
        path : path-like
            Destination file or .zip archive.
        format : str, optional
            Infer 'icgem' from a .gfc file or member name by default.
            Specify 'icgem' explicitly for a different text suffix.
        member : str, optional
            Safe file name required only for ZIP output.
        overwrite : bool, optional
            Allow atomic replacement of the entire destination.
            The default refuses existing files.

        Raises
        ------
        FileExistsError
            If the destination exists and overwrite is False.
        ValueError
            For unsupported conventions, a frame, omitted degrees,
            inactive error notes or an invalid destination.

        Notes
        -----
        Write canonical fully normalised coefficients through degree
        2190 at most. Reload to obtain the new file identity. Original
        comments and spelling are not preserved.

        Examples
        --------
        >>> from pathlib import Path
        >>> from tempfile import TemporaryDirectory
        >>> from thegeodesy import u
        >>> from thegeodesy.numerics import Harmonics
        >>> from pygeoid.models import GlobalGravityModel
        >>> model = GlobalGravityModel(name="Small", body="Earth", tide_system=None,
        ...     gm=3.986e14*u.m**3/u.s**2, radius=6378137*u.m,
        ...     coefficients=Harmonics([1], [0]))
        >>> with TemporaryDirectory() as directory:
        ...     path = Path(directory) / "small.gfc"
        ...     model.to_file(path)
        ...     copy = GlobalGravityModel.from_file(path)
        >>> copy.coefficients.cosine.tolist()
        [1.0]
        """
        from pygeoid._model_files import _to_file

        return _to_file(self, path, format=format, member=member, overwrite=overwrite)

    def to_tide_system(self, target, *, amplitude, k20=0.30190):
        """Convert Earth C20 between tide-free and zero-tide conventions.

        Parameters
        ----------
        target : {'zero-tide', 'tide-free'}
            Distinct target permanent tide system.
        amplitude : pint.Quantity
            Signed fully normalised degree-two potential amplitude at the
            GRS80 radius (m²/s²).
        k20 : float, optional
            Positive degree-two Love number, default 0.30190.

        Returns
        -------
        GravityModel
            Converted model retaining source and errors. The original is
            unchanged. Amplitude and Love number are treated as exact.

        Raises
        ------
        TypeError, ValueError
            If degree two is absent, the model is not an Earth field,
            the tide systems are unsupported or equal, or the supplied
            parameters are invalid.

        See Also
        --------
        pygeoid.models.convert_tide : Correction formula and conventions.

        Notes
        -----
        Apply this correction at the original tide processing radius
        before changing the expansion radius with with_reference.

        Examples
        --------
        >>> from pygeoid import u
        >>> from pygeoid.models import GlobalGravityModel
        >>> from thegeodesy.numerics import Harmonics
        >>> model = GlobalGravityModel(
        ...     name="Synthetic", body="Earth", tide_system="tide-free",
        ...     gm=3.986e14*u.m**3/u.s**2, radius=6378137*u.m,
        ...     coefficients=Harmonics([1, 0, 0, 0, 0, 0], [0]*6))
        >>> result = model.to_tide_system("zero-tide", amplitude=-0.87*u.m**2/u.s**2)
        >>> result.tide_system, model.tide_system
        ('zero-tide', 'tide-free')
        """
        from ._evaluation import convert_tide

        return convert_tide(self, target, amplitude=amplitude, k20=k20)

    def with_reference(self, *, gm, radius):
        """Express the same static field with supplied expansion constants.

        Parameters
        ----------
        gm : pint.Quantity
            Positive scalar gravitational parameter in m³/s² or equivalent.
        radius : pint.Quantity
            Positive scalar expansion radius in metres or equivalent.

        Returns
        -------
        GravityModel
            Rescaled coefficients and standard errors with retained source
            and conventions. The constants are treated as exact. The
            original model is returned if both constants are unchanged.

        Raises
        ------
        TypeError
            If a constant lacks units from the shared registry.
        ValueError
            If either constant is invalid or a nonzero coefficient or
            standard error cannot be represented at the new reference.

        Notes
        -----
        The potential at degree n is proportional to GM times R raised
        to n. Preserving this product with each coefficient requires
        multiplying both coefficients and standard errors by
        :math:`(GM_{old}/GM_{new})(R_{old}/R_{new})^n`.
        This changes neither the tide system nor the reference frame.

        Examples
        --------
        >>> from pygeoid import u
        >>> from pygeoid.models import GlobalGravityModel
        >>> from thegeodesy.numerics import Harmonics
        >>> model = GlobalGravityModel(name="Example", body="Earth",
        ...     coefficients=Harmonics([1, 0, 0.02], [0, 0, 0]),
        ...     gm=4e14*u.m**3/u.s**2, radius=6000*u.km, tide_system=None)
        >>> other = model.with_reference(gm=model.gm, radius=3000*u.km)
        >>> other.coefficients.cosine.tolist()
        [1.0, 0.0, 0.04]
        """
        gm = _constant(gm, u.m**3 / u.s**2)
        radius = _constant(radius, u.m)
        if gm == self.gm and radius == self.radius:
            return self

        def ratio(a, b):
            am, ae = np.frexp(a.magnitude)
            bm, be = np.frexp(b.magnitude)
            mantissa = Decimal.from_float(float(am)) / Decimal.from_float(float(bm))
            return mantissa, int(ae) - int(be)

        # Rounding a near-unity radius ratio to binary64 before exponentiation
        # can distort the small change at high degree. Use guard digits once
        # per degree and a separate binary exponent for extreme references.
        factors = []
        with localcontext(Context(prec=36)):
            factor, exponent = ratio(self.gm, gm)
            radial, radial_exp = ratio(self.radius, radius)
            for _ in range(self.degree + 1):
                if factor >= 1:
                    factor /= 2
                    exponent += 1
                elif factor < Decimal("0.5"):
                    factor *= 2
                    exponent -= 1
                factors.append((float(factor), exponent))
                factor *= radial
                exponent += radial_exp

        def rescale(series):
            channels = []
            for values in (series.cosine, series.sine):
                out = np.empty_like(values)
                for n, (mantissa, exp) in enumerate(factors):
                    lo, hi = harmonic_index(n, 0), harmonic_size(n)
                    chunk = values[lo:hi]
                    m, e = np.frexp(chunk)
                    with np.errstate(over="ignore", under="ignore"):
                        result = np.ldexp(m * mantissa, e.astype(np.int64) + exp)
                    if np.any(~np.isfinite(result)) or np.any(
                        (chunk != 0) & (result == 0)
                    ):
                        raise ValueError(f"Unrepresentable coefficient at degree {n}")
                    out[lo:hi] = result
                channels.append(out)
            return Harmonics(*channels)

        return replace(
            self,
            gm=gm,
            radius=radius,
            coefficients=rescale(self.coefficients),
            errors={key: rescale(value) for key, value in self.errors.items()},
        )

    def select(self, *, min_degree=None, max_degree=None):
        """Select an inclusive band without changing the source coefficients.

        Parameters
        ----------
        min_degree, max_degree : int, optional
            Lowest and highest degrees. Each defaults to the corresponding
            current limit. Selection cannot restore previously removed terms.

        Returns
        -------
        GravityModel
            A new model with lower degrees zeroed and higher degrees
            truncated in both coefficients and errors. The original
            source, body and reference constants are retained.
        """
        lo = self.first_degree if min_degree is None else min_degree
        hi = self.degree if max_degree is None else max_degree
        _range(lo, hi, self.first_degree, self.degree)
        start = harmonic_size(int(lo) - 1) if lo else 0
        end = harmonic_size(hi)

        def band(series):
            c, s = series.cosine[:end].copy(), series.sine[:end].copy()
            c[:start] = s[:start] = 0
            return Harmonics(c, s)

        return replace(
            self,
            coefficients=band(self.coefficients),
            first_degree=int(lo),
            errors={k: band(v) for k, v in self.errors.items()},
        )


def _range(lo, hi, first, last):
    if any(not isinstance(n, Integral) or isinstance(n, bool) for n in (lo, hi)):
        raise TypeError("Expected integer degrees")
    if not first <= lo <= hi <= last:
        raise ValueError("Degree selection exceeds the available band")
