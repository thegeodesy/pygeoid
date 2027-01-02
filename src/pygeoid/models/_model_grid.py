"""Rectangular labelled evaluation using the existing site and ring kernels."""

from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.fields import FieldSites
from thegeodesy.geometry import paired_sites
from thegeodesy.gravity import centrifugal
from thegeodesy.metrology import Quantity, magnitude_in
from thegeodesy.referencing import Epoch

from ._grid_curvature import _grid_curvature, _grid_norm
from ._local_acceleration import _components, _project_acceleration, _project_vectors
from ._regular_sampling import _regular_sampling


class _GridSamples(NamedTuple):
    """A row-major measured vector with a rectangular nominal view."""

    values: Quantity
    shape: tuple[int, int]

    @property
    def nominal(self):
        return self.values.nominal.reshape(self.shape)


class _GridEvaluation(NamedTuple):
    model: object
    latitude: u.Quantity
    longitude: u.Quantity
    height: u.Quantity
    ellipsoid: object
    frame: str
    epoch: Epoch
    tide_system: str
    mask: np.ndarray
    omega: u.Quantity | Quantity | None
    gravitational_potential: _GridSamples
    gravitational_acceleration: tuple[_GridSamples, ...]
    centrifugal_acceleration: tuple[_GridSamples, ...]
    total_acceleration: tuple[_GridSamples, ...]
    sampling: tuple[str, ...]

    @property
    def ids(self):
        return np.arange(self.mask.size).astype(str).reshape(self.mask.shape)

    @property
    def axes(self):
        return ("latitude", "longitude")

    @property
    def components(self):
        return ("north", "east", "down")

    def gravitation(self):
        """Return the gravitation magnitude in m/s², excluding rotation.

        The rectangular nominal view retains the original node order and
        mask convention (nominal values remain). Signed responses of the
        gravitational acceleration components are retained in values.
        """
        return _GridSamples(
            _grid_norm(self.gravitational_acceleration), self.mask.shape
        )

    def gravity(self):
        """Return the total gravity magnitude in m/s².

        Take the norm after adding the gravitational and centrifugal
        vectors, retaining shared signed responses and original grid mask
        convention. Without spin this equals gravitation.
        """
        return _GridSamples(_grid_norm(self.total_acceleration), self.mask.shape)

    def height_anomaly_zero(
        self,
        *,
        reference,
        vertical_reference,
        include_zero_degree,
        datum,
        w0=None,
        block_size=64,
    ):
        """Return the linear Bruns height anomaly T(0)/gamma(0), in metres.

        The original geodetic axes and missing mask are retained, but the
        model and closed normal field are evaluated at zero ellipsoidal
        height, irrespective of the original grid heights. This is not a
        terrain-corrected geoid. See gravity_disturbance_sa for reference
        declarations. An optional W0 adds (U0-W0)/gamma once.
        """
        from ._grid_anomalies import _grid_anomaly

        return _grid_anomaly(
            self,
            "height_anomaly_zero",
            reference=reference,
            vertical_reference=vertical_reference,
            include_zero_degree=include_zero_degree,
            datum=datum,
            w0=w0,
            block_size=block_size,
        )

    def gravity_disturbance_sa(
        self,
        *,
        reference,
        vertical_reference,
        include_zero_degree,
        datum,
        block_size=64,
    ):
        """Return the spherical approximation -dT/dr, in m/s².

        Parameters
        ----------
        reference : GravityReference
            Matching normal ellipsoid, epoch, tide and rotation. Subtract
            its gravitational zonals through the model degree, in the
            model's harmonic basis; common centrifugal terms cancel.
        vertical_reference : VerticalReference
            Declared ellipsoidal datum and matching tide convention.
        include_zero_degree : bool
            Include or omit the residual monopole. Complete support from
            degree zero is required in either case.
        datum : str
            Common potential datum declaration, matching reference.
        block_size : int, optional
            Maximum paired sites per harmonic evaluation.

        Returns
        -------
        NamedTuple
            Effective surface and labelled samples in row-major order,
            with a rectangular nominal view (NaN at missing nodes).

        Notes
        -----
        The radius is the actual geocentric radius at the requested
        ellipsoidal height, not the expansion radius. The signed inward
        radial projection is not the norm of the disturbing gradient.
        The normal expansion is finite; no exact closed-field derivative
        or terrain continuation is inferred. No datum offset enters the
        acceleration.

        Examples
        --------
        >>> from thegeodesy.geometry import Ellipsoid
        >>> from thegeodesy.gravity import LevelEllipsoid
        >>> from thegeodesy.numerics import Harmonics
        >>> from thegeodesy.referencing.heights import VerticalReference
        >>> from pygeoid.models import GlobalGravityModel, GravityReference
        >>> e = Ellipsoid("S", "Earth", 2*u.m, 0)
        >>> t = Epoch(2451545, scale="tt")
        >>> m = GlobalGravityModel(
        ...     name="Control", body="Earth", frame="F", tide_system="zero-tide",
        ...     gm=8*u.m**3/u.s**2, radius=3*u.m, coefficients=Harmonics([1],[0]))
        >>> ref = GravityReference(
        ...     LevelEllipsoid(e, 4*u.m**3/u.s**2, 0*u.rad/u.s), radius=2*u.m,
        ...     u0=2*u.m**2/u.s**2, epoch=t, tide_system="zero-tide",
        ...     datum="D", provenance="synthetic")
        >>> g = m.evaluate_grid([0]*u.deg, [0]*u.deg, 2*u.m,
        ...     ellipsoid=e, frame="F", epoch=t, tide_system="zero-tide",
        ...     mask=[[False]])
        >>> vr = VerticalReference("ellipsoidal", "F", "zero-tide")
        >>> kw = dict(reference=ref, datum="D", include_zero_degree=True,
        ...           vertical_reference=vr)
        >>> g.gravity_disturbance_sa(**kw).nominal.magnitude.tolist()
        [[0.25]]
        >>> g.gravity_anomaly_sa(**kw).nominal.magnitude.tolist()
        [[-0.25]]
        >>> g.height_anomaly_zero(**kw).nominal.magnitude.tolist()
        [[2.0]]
        """
        from ._grid_anomalies import _grid_anomaly

        return _grid_anomaly(
            self,
            "gravity_disturbance_sa",
            reference=reference,
            vertical_reference=vertical_reference,
            include_zero_degree=include_zero_degree,
            datum=datum,
            block_size=block_size,
        )

    def gravity_anomaly_sa(
        self,
        *,
        reference,
        vertical_reference,
        include_zero_degree,
        datum,
        block_size=64,
    ):
        """Return the spherical anomaly -dT/dr - 2T/r, in m/s².

        Use the same finite disturbing field, support and conventions as
        gravity_disturbance_sa. Each degree contributes (n-1) T_n/r;
        degree one cancels exactly. No datum potential offset is used.
        """
        from ._grid_anomalies import _grid_anomaly

        return _grid_anomaly(
            self,
            "gravity_anomaly_sa",
            reference=reference,
            vertical_reference=vertical_reference,
            include_zero_degree=include_zero_degree,
            datum=datum,
            block_size=block_size,
        )

    def radial_curvature(
        self,
        reference,
        *,
        reference_epoch,
        datum,
        reference_datum,
        min_degree,
        max_degree,
        gm,
        radius,
        complete,
        slab_size=8,
        block_size=64,
    ):
        """Return the second outward radial derivative of T in Eotvos.

        Parameters
        ----------
        reference : GravityModel
            Explicit gravitational harmonic reference, with the same body,
            frame and permanent tide convention as the evaluated model.
        reference_epoch : Epoch
            Scalar epoch of the declared reference, matching the grid.
        datum, reference_datum : str
            Caller declarations of matching potential datum. No datum
            realisation or conversion is performed.
        min_degree, max_degree : int
            Explicit inclusive residual band, including zero if requested.
        gm, radius : pint.Quantity
            Common gravitational parameter (m³/s²) and expansion radius
            (m), not the evaluation radius or ellipsoidal height.
        complete : tuple of bool
            Both operands have complete support over the declared band.
        slab_size, block_size : int
            Maximum latitude rows per slab and paired nodes per block.

        Returns
        -------
        pint.Quantity
            Curvature at the stored ellipsoidal heights, in E
            (1 E = 1e-9 s⁻²), in latitude-by-longitude order. Missing nodes
            are NaN with the original mask and seam identities retained.

        Notes
        -----
        T is the model minus the explicitly supplied gravitational harmonic
        reference, after aligning the coefficients. This is W-U only if
        the supplied fields represent those potentials with identical
        rotation; neither a normal field nor its coefficient expansion is
        inferred. Rotational terms are excluded from both operands,
        regardless of the spin used for the stored acceleration result.
        At fixed geocentric angles, each degree contributes
        (n+1)(n+2) T_n / r² with the actual geocentric radius r. No
        continuation to a different height or geodetic-normal derivative
        is implied. Results are nominal: coefficient marginal uncertainties
        do not define a joint response or covariance.

        Examples
        --------
        >>> from thegeodesy.geometry import Ellipsoid
        >>> from thegeodesy.numerics import Harmonics
        >>> from pygeoid.models import GlobalGravityModel
        >>> m = GlobalGravityModel(
        ...     name="Sphere", body="Earth", frame="F", tide_system="zero-tide",
        ...     gm=4*u.m**3/u.s**2, radius=2*u.m,
        ...     coefficients=Harmonics([1], [0]))
        >>> epoch = Epoch(2451545, scale="tt")
        >>> g = m.evaluate_grid(
        ...     [0]*u.deg, [0, 180]*u.deg, 0*u.m,
        ...     ellipsoid=Ellipsoid("S", "Earth", 2*u.m, 0),
        ...     frame="F", epoch=epoch, tide_system="zero-tide",
        ...     mask=[[False, False]])
        >>> g.gravitational_potential.nominal.magnitude.tolist()
        [[2.0, 2.0]]
        >>> g.gravitation().nominal.magnitude.tolist()
        [[1.0, 1.0]]
        >>> g.gravity().nominal.magnitude.tolist()
        [[1.0, 1.0]]
        >>> g.radial_curvature(
        ...     m, reference_epoch=epoch, datum="D", reference_datum="D",
        ...     min_degree=0, max_degree=0, gm=m.gm, radius=m.radius,
        ...     complete=(True, True)).m_as(u.E).tolist()
        [[0.0, 0.0]]
        """
        return _grid_curvature(
            self,
            reference,
            reference_epoch=reference_epoch,
            datum=datum,
            reference_datum=reference_datum,
            min_degree=min_degree,
            max_degree=max_degree,
            gm=gm,
            radius=radius,
            complete=complete,
            slab_size=slab_size,
            block_size=block_size,
        )


def _evaluate_grid(
    model,
    latitude,
    longitude,
    height,
    *,
    ellipsoid,
    frame,
    epoch,
    tide_system,
    mask,
    omega,
    block_size,
    opt_in,
):
    def exact(value, unit):
        raw = magnitude_in(value, unit)
        x = np.asarray(raw)
        if (
            np.ma.is_masked(raw)
            or x.dtype.kind not in "fiu"
            or not np.isfinite(x).all()
        ):
            raise ValueError("Expected finite unmasked real grid coordinates")
        # Promote before latitude bounds and polar meridian wrapping.
        # Small or unsigned integer coordinates cannot hold these offsets.
        with np.errstate(over="ignore"):
            result = x.astype(float, copy=False)
        if not np.isfinite(result).all():
            raise ValueError("Unrepresentable grid coordinates")
        return result

    y, x, h = (exact(latitude, u.deg), exact(longitude, u.deg), exact(height, u.m))
    if y.ndim != 1 or x.ndim != 1 or not y.size or not x.size:
        raise ValueError("Expected nonempty one-dimensional grid axes")
    shape = (len(y), len(x))
    if h.shape not in ((), shape) or np.any(np.abs(y) > 90):
        raise ValueError("Invalid latitude or grid height")
    if (
        np.ma.is_masked(mask)
        or np.asarray(mask).dtype != bool
        or np.shape(mask) != shape
    ):
        raise ValueError("Invalid explicit grid mask")
    if (
        tide_system not in ("zero-tide", "mean-tide", "tide-free")
        or tide_system != model.tide_system
        or model.frame is None
        or model.frame != frame
        or model.body != ellipsoid.body
        or not isinstance(epoch, Epoch)
        or epoch.shape
    ):
        raise ValueError("Incompatible or unknown grid convention")
    if type(opt_in) is not bool:
        raise ValueError("Explicit ring opt-in required")
    mask = np.array(mask, copy=True)
    spin = 0 * u.rad / u.s if omega is None else omega
    nominal_h = np.broadcast_to(h, shape)
    values = [[] for _ in range(10)]
    sampling = []
    for tag, idx, sample, missing in _regular_sampling(
        model,
        y * u.deg,
        x * u.deg,
        h * u.m,
        opt_in=opt_in,
        ellipsoid=ellipsoid,
        frame=frame,
        epoch=epoch,
        tide_system=tide_system,
        mask=mask,
        block_size=block_size,
    ):
        i, j = np.divmod(idx, len(x))
        keys = tuple(map(str, idx))
        poles = {
            k: ((x[jj] + 180) % 360 - 180) * u.deg
            for k, ii, jj in zip(keys, i, j, strict=True)
            if abs(y[ii]) == 90
        }
        if tag == "ring":
            points = paired_sites(
                keys,
                y[i] * u.deg,
                x[j] * u.deg,
                nominal_h[i, j] * u.m,
                ellipsoid=ellipsoid,
                frame=frame,
                epoch=epoch,
            )
            sites = FieldSites(dict(zip(keys, points, strict=True)))
            rotation = centrifugal(sites, spin, body=model.body)
            rows = _project_vectors(
                sample.cartesian.reshape(-1, 3),
                _components(rotation, True),
                missing,
                sites,
                poles,
                measured=True,
            )
            potential = [Quantity.exact(v) for v in sample.field.potential.ravel()]
        else:
            sites = sample.field.samples.sites
            rows = _project_acceleration(
                sample,
                missing,
                sites,
                body=model.body,
                omega=spin,
                pole_longitudes=poles,
                measured=True,
            )
            potential = sample.field.samples.rows.values
        values[0].extend(potential)
        for row in rows:
            for column in range(3):
                for axis in range(3):
                    values[1 + 3 * column + axis].append(row[2 + column][axis])
        sampling.append(tag)

    def grid(rows):
        return _GridSamples(Quantity.stack(rows), shape)

    result = tuple(map(grid, values))
    return _GridEvaluation(
        model,
        y.copy() * u.deg,
        x.copy() * u.deg,
        nominal_h.copy() * u.m,
        ellipsoid,
        frame,
        epoch,
        tide_system,
        mask,
        None if omega is None else omega.to(u.rad / u.s),
        result[0],
        result[1:4],
        result[4:7],
        result[7:10],
        tuple(sampling),
    )
