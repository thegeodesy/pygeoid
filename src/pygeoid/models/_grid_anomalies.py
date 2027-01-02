"""Height and spherical gravity approximations on resolved grid supports."""

from dataclasses import replace
from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.gravity import harmonic_field, subtract_normal_zonals
from thegeodesy.metrology import Quantity
from thegeodesy.referencing.heights import Height, VerticalReference

from ._degree_filter import _degree_filter
from ._evaluation_surface import _evaluation_surface, _EvaluationSurface
from ._height_anomaly import _scalar_magnitude
from ._normal_difference import _same_position
from ._reference_settings import GravityReference
from ._surface_policy import _resolve_evaluation_heights


class _GridAnomaly(NamedTuple):
    quantity: str
    surface: _EvaluationSurface
    samples: ObservationVector
    reference: GravityReference
    include_zero_degree: bool
    w0: u.Quantity | None

    @property
    def nominal(self):
        """Rectangular nominal values, with NaN at missing nodes."""
        values = self.samples.values.nominal
        return (
            np.where(self.samples.mask, np.nan, values.magnitude).reshape(
                self.surface.shape
            )
            * values.units
        )

    def difference(self, other):
        """Subtract the same functional on matching effective dated supports.

        Returns a labelled ObservationVector with the union of missing
        flags. Requested heights are not used for matching fixed surfaces.
        Coordinates at missing nodes are not treated as evidence.
        """
        if not isinstance(other, _GridAnomaly):
            raise TypeError("Expected a grid anomaly")
        a, b = self.surface, other.surface
        if (
            self.quantity != other.quantity
            or self.reference != other.reference
            or self.include_zero_degree != other.include_zero_degree
            or self.w0 != other.w0
            or (a.ids, a.shape, a.reference, a.ellipsoid, a.frame, a.epoch)
            != (b.ids, b.shape, b.reference, b.ellipsoid, b.frame, b.epoch)
            or not np.array_equal(a.latitude.m_as(u.rad), b.latitude.m_as(u.rad))
            or not np.array_equal(a.longitude.m_as(u.rad), b.longitude.m_as(u.rad))
        ):
            raise ValueError("Incompatible anomaly conventions or effective support")
        missing = np.logical_or(a.mask, b.mask)
        for key, flag in zip(a.ids, missing, strict=True):
            if not flag and not _same_position(
                a.sites.points[key].position, b.sites.points[key].position
            ):
                raise ValueError("Anomalies do not share effective positions")
        return ObservationVector(
            a.ids, self.samples.values - other.samples.values, missing
        )


def _grid_anomaly(
    grid,
    quantity,
    *,
    reference,
    vertical_reference,
    include_zero_degree,
    datum,
    w0=None,
    block_size=64,
):
    if (
        not isinstance(reference, GravityReference)
        or not isinstance(vertical_reference, VerticalReference)
        or vertical_reference.tide != grid.tide_system
        or reference.ellipsoid != grid.ellipsoid
        or reference.epoch != grid.epoch
        or reference.tide_system != grid.tide_system
        or reference.datum != datum
        or type(include_zero_degree) is not bool
        or type(block_size) is not int
        or block_size < 1
        or grid.model.first_degree != 0
        or (
            grid.model.source
            and any("omitted" in note.lower() for note in grid.model.source.notes)
        )
    ):
        raise ValueError("Incompatible anomaly reference or incomplete support")
    spin = 0 * u.rad / u.s if grid.omega is None else grid.omega
    if isinstance(spin, Quantity):
        if spin.responses:
            raise ValueError("Expected exact matching rotation")
        spin = spin.nominal
    if spin != reference.omega:
        raise ValueError("Incompatible model and normal rotation")
    fixed = quantity == "height_anomaly_zero"
    if not fixed and w0 is not None:
        raise ValueError("Potential datum offset applies only to height anomaly")
    if w0 is not None:
        w0 = _scalar_magnitude(w0, u.m**2 / u.s**2) * u.m**2 / u.s**2
    ids = tuple(grid.ids.ravel())
    # Both fixed Bruns ratios and geoid approximations use h=0; this
    # shares the geometry rule only, not a terrain/geoid correction.
    (policy,) = _resolve_evaluation_heights(
        ids,
        ("geoid" if fixed else quantity,),
        target=vertical_reference,
        body=grid.model.body,
        frame=grid.frame,
        epoch=grid.epoch,
        requested=(ids, grid.height.ravel(), vertical_reference, grid.mask.ravel()),
    )
    heights = policy.actual_height
    surface = _evaluation_surface(
        grid.latitude,
        grid.longitude,
        ids=ids,
        ellipsoid=grid.ellipsoid,
        reference=vertical_reference,
        frame=grid.frame,
        epoch=grid.epoch,
        surface="ellipsoid",
        height=Height(heights.values, vertical_reference),
        mask=grid.mask | np.asarray(heights.mask).reshape(grid.mask.shape),
    )
    unit = u.m if fixed else u.m / u.s**2
    active = {}
    if surface.sites is not None:
        if fixed:
            poles = {
                key: local.pole_longitude
                for key, local in zip(ids, surface.local_frames, strict=True)
                if local is not None and local.pole_longitude is not None
            }
            result = grid.model.height_anomaly_sites(
                surface.sites,
                reference=reference,
                at_zero=False,
                include_zero_degree=include_zero_degree,
                include_datum=w0 is not None,
                datum=datum,
                w0=w0,
                mask=[False] * len(surface.sites.ids),
                pole_longitudes=poles,
                block_size=block_size,
            ).total
        else:
            coeff = subtract_normal_zonals(
                grid.model.coefficients,
                gm=grid.model.gm,
                reference_radius=grid.model.radius,
                field=reference.field,
            )
            residual = replace(
                grid.model,
                name="Disturbing potential",
                source=None,
                errors={},
                coefficients=coeff,
            )
            n = np.arange(residual.degree + 1)
            # Anomaly = sum((n-1) T_n/r). Apply the degree factors before
            # synthesis, avoiding cancellation of separately rounded fields.
            factors = (
                (n - 1) / (n + 1)
                if quantity == "gravity_anomaly_sa"
                else np.ones(n.size)
            )
            if not include_zero_degree:
                factors[0] = 0
            residual = _degree_filter(residual, n, factors, complete=True)
            field = harmonic_field(
                residual.coefficients,
                surface.geocentric_latitude.active.values.nominal,
                surface.geocentric_longitude.active.values.nominal,
                surface.geocentric_radius.active.values.nominal,
                gm=residual.gm,
                reference_radius=residual.radius,
                block_size=block_size,
            )
            result = ObservationVector(
                surface.sites.ids, Quantity.exact(-field.outward)
            )
        active = dict(zip(result.ids, result.values.to(unit), strict=True))
    zero = Quantity.exact(0 * unit)
    samples = ObservationVector(
        ids, Quantity.stack(active.get(key, zero) for key in ids), surface.mask
    )
    return _GridAnomaly(quantity, surface, samples, reference, include_zero_degree, w0)
