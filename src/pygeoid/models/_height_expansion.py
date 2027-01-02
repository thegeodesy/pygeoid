"""Angular height expansions independent of gravitational field models."""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid, geodetic_to_geocentric
from thegeodesy.metrology import magnitude_in
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch
from thegeodesy.referencing.heights import VerticalReference

from ._gravity import _ids
from ._harmonic_heights import _harmonic_heights
from ._model import _label


class _HeightSamples(NamedTuple):
    expansion: "HeightExpansion"
    ids: tuple[str, ...]
    latitude: u.Quantity
    latitude_kind: str
    geocentric_latitude: u.Quantity
    longitude: u.Quantity
    height: u.Quantity
    missing: np.ndarray


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class HeightExpansion:
    """Represent a scalar angular relief series in explicit length units.

    Parameters
    ----------
    name : str
        Identity of the supplied height expansion.
    coefficients : thegeodesy.numerics.Harmonics
        Complete packed real cosine and sine coefficients, including an
        explicit C00 and zero zonal sines. Magnitudes are in unit.
        No coefficient is inferred from a missing observation.
    normalisation : {'4pi'}
        Explicit fully normalised real basis without Condon–Shortley
        phase, as stored by Harmonics. Other source bases must already
        have been converted; no normalisation is guessed.
    unit : pint.Unit
        Length unit of the coefficients.
    ellipsoid : thegeodesy.geometry.Ellipsoid
        Reference geometry and body for angular labelling, not a radial
        weighting of the expansion.
    reference : thegeodesy.referencing.heights.VerticalReference
        Declared height type, vertical datum and permanent tide convention.
        The caller declares compatibility with the labelling geometry.
    surface, frame : str
        Explicit surface identity/policy and body-fixed frame.
    epoch : thegeodesy.referencing.Epoch or None
        Scalar epoch or an explicitly static surface (None).

    Notes
    -----
    This is not a GravityModel. No GM/r, degree or radial factor, gravity
    normalisation, datum offset or physical continuation is applied.

    Examples
    --------
    >>> from thegeodesy.referencing.heights import VerticalReference
    >>> ref = VerticalReference("ellipsoidal", "F datum", "zero-tide")
    >>> e = Ellipsoid("sphere", "Earth", 2*u.m, 0)
    >>> model = HeightExpansion(
    ...     name="Relief", coefficients=Harmonics([3], [0]),
    ...     unit=u.cm, normalisation="4pi", ellipsoid=e, reference=ref,
    ...     surface="signed terrain", frame="F", epoch=None)
    >>> model.evaluate(
    ...     [0, 90]*u.deg, [0, 40]*u.deg, ids=("a", "b"),
    ...     latitude_kind="geocentric", ellipsoid=e, reference=ref,
    ...     frame="F", surface="signed terrain", epoch=None,
    ...     missing=[False, False]).height.magnitude.tolist()
    [0.03, 0.03]
    """

    name: str
    coefficients: Harmonics
    normalisation: str
    unit: u.Unit
    ellipsoid: Ellipsoid
    reference: VerticalReference
    surface: str
    frame: str
    epoch: Epoch | None

    def __post_init__(self):
        for label in (self.name, self.surface, self.frame):
            _label(label)
        if not isinstance(self.coefficients, Harmonics):
            raise TypeError("Expected height Harmonics")
        if self.coefficients.degree > 2190:
            raise ValueError("Surface synthesis supports degrees through 2190")
        if self.normalisation != "4pi":
            raise ValueError("Require the explicit phase-free 4pi basis")
        if not isinstance(self.unit, u.Unit):
            raise TypeError("Expected a height coefficient unit")
        magnitude_in(1 * self.unit, u.m)
        if (
            not isinstance(self.ellipsoid, Ellipsoid)
            or not isinstance(self.reference, VerticalReference)
            or self.reference.kind == "local"
            or self.reference.tide is None
            or self.epoch is not None
            and (not isinstance(self.epoch, Epoch) or self.epoch.shape != ())
        ):
            raise ValueError("Expected explicit compatible height reference")

    def evaluate(
        self,
        latitude,
        longitude,
        *,
        ids,
        latitude_kind,
        ellipsoid,
        reference,
        frame,
        surface,
        epoch,
        missing,
        block_size=64,
    ):
        """Evaluate the height series on labelled, paired angular sites.

        Parameters
        ----------
        latitude, longitude : pint.Quantity
            Matching one-dimensional angular coordinates in supplied ID
            order; east-positive longitude retains the declared meridian.
        ids : sequence of str
            Distinct evaluation identities; repeated coordinates are valid.
        latitude_kind : {'geocentric', 'geodetic'}
            Geocentric latitude enters the basis directly. Geodetic labels
            are converted on the declared zero-height ellipsoid; the
            evaluated relief is not fed back into the angular geometry.
        ellipsoid, reference, frame, surface, epoch
            Explicit caller declarations matching this expansion exactly.
            No coordinate, height or epoch transformation is inferred.
        missing : array-like of bool
            True indicates omitted samples, not zero height.
        block_size : int, optional
            Maximum number of paired sites per harmonic synthesis block.

        Returns
        -------
        _HeightSamples
            Expansion, ordered labels and angular coordinates in radians,
            both latitude conventions, values in metres and missing mask.
            Missing heights are NaN; a declared zero height remains zero.
        """
        if (
            ellipsoid != self.ellipsoid
            or reference != self.reference
            or frame != self.frame
            or surface != self.surface
            or epoch != self.epoch
            or latitude_kind not in ("geodetic", "geocentric")
            or type(block_size) is not int
            or block_size <= 0
        ):
            raise ValueError("Incompatible height evaluation convention")
        ids = _ids(ids)

        def angles(quantity):
            raw = magnitude_in(quantity, u.rad)
            a = np.asarray(raw)
            if (
                np.ma.isMaskedArray(raw)
                or a.dtype.kind not in "fiu"
                or a.shape != (len(ids),)
                or not np.isfinite(a).all()
            ):
                raise ValueError("Expected finite unmasked paired angles")
            a = a.astype(float)
            if not np.isfinite(a).all():
                raise ValueError("Unrepresentable angular coordinates")
            return a * u.rad

        lat, lon = angles(latitude), angles(longitude)
        if np.any(abs(lat.magnitude) > np.pi / 2):
            raise ValueError("Latitude outside ±90 degrees")
        psi = (
            geodetic_to_geocentric(lat, lon, 0 * u.m, ellipsoid=ellipsoid).latitude
            if latitude_kind == "geodetic"
            else lat
        )
        labels, height, mask = _harmonic_heights(
            self.coefficients,
            psi,
            lon,
            unit=self.unit,
            ids=ids,
            missing=missing,
            block_size=block_size,
        )
        return _HeightSamples(self, labels, lat, latitude_kind, psi, lon, height, mask)
