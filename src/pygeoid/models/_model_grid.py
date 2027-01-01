"""Rectangular labelled evaluation using the existing site and ring kernels."""

from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.fields import FieldSites
from thegeodesy.geometry import paired_sites
from thegeodesy.gravity import centrifugal
from thegeodesy.metrology import Quantity, magnitude_in
from thegeodesy.referencing import Epoch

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
