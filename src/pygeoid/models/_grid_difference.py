"""Signed differences of fields on explicitly identical ordered grids."""

from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.metrology import Quantity, magnitude_in
from thegeodesy.referencing import Epoch

from ._model import GravityModel
from ._model_grid import _GridEvaluation, _GridSamples


class _GridDifference(NamedTuple):
    left: _GridEvaluation
    right: _GridEvaluation
    mask: np.ndarray
    gravitational_potential: _GridSamples
    gravitational_acceleration: tuple[_GridSamples, ...]
    centrifugal_acceleration: tuple[_GridSamples, ...]
    total_acceleration: tuple[_GridSamples, ...]

    @property
    def ids(self):
        return self.left.ids

    @property
    def axes(self):
        return self.left.axes

    @property
    def components(self):
        return self.left.components

    @property
    def degree_ranges(self):
        return tuple(
            (g.model.first_degree, g.model.degree) for g in (self.left, self.right)
        )

    @property
    def sources(self):
        return self.left.model.source, self.right.model.source

    @property
    def spins(self):
        return self.left.omega, self.right.omega


def _geometry(grid):
    if (
        not isinstance(grid.model, GravityModel)
        or grid.frame is None
        or grid.frame != grid.model.frame
        or grid.tide_system not in ("zero-tide", "mean-tide", "tide-free")
        or grid.tide_system != grid.model.tide_system
        or not isinstance(grid.ellipsoid, Ellipsoid)
        or grid.ellipsoid.body != grid.model.body
        or not isinstance(grid.epoch, Epoch)
        or grid.epoch.shape != ()
    ):
        raise ValueError("Incompatible grid physical convention")

    def exact(value, unit):
        raw = magnitude_in(value, unit)
        values = np.asarray(raw)
        if (
            np.ma.is_masked(raw)
            or values.dtype.kind not in "fiu"
            or not np.isfinite(values).all()
        ):
            raise ValueError("Invalid grid geometry")
        return values

    y, x, height = (
        exact(grid.latitude, u.deg),
        exact(grid.longitude, u.deg),
        exact(grid.height, u.m),
    )
    if y.ndim != 1 or x.ndim != 1 or not y.size or not x.size or np.any(abs(y) > 90):
        raise ValueError("Invalid grid axes")
    shape = (y.size, x.size)
    mask = np.asarray(grid.mask)
    if (
        height.shape != shape
        or np.ma.is_masked(grid.mask)
        or mask.shape != shape
        or mask.dtype != bool
    ):
        raise ValueError("Invalid grid height or missing mask")
    spin = grid.omega
    if spin is not None:
        spin = exact(spin.nominal if isinstance(spin, Quantity) else spin, u.rad / u.s)
        if spin.ndim or spin < 0:
            raise ValueError("Invalid grid spin")
    return (y, x, height), mask, spin


def _grid_difference(left, right):
    """Subtract two evaluated rectangular fields (left minus right).

    Parameters
    ----------
    left, right : _GridEvaluation
        Results of the public evaluate_grid method, at the same ordered
        geodetic axes and effective heights, ellipsoid, body, frame,
        epoch and known permanent tide convention. Require equal nominal
        spin (both omitted or both explicitly equal). No relabelling,
        interpolation, longitude wrapping or approximate alignment.

    Returns
    -------
    _GridDifference
        Original evaluations, union missing mask and signed differences
        of gravitational potential (m²/s²) and gravitational, centrifugal
        and total acceleration (m/s²) in north, east, down order.
        Retain input source identities, expansion constants, degree
        ranges and spin declarations independently. Signed common
        Quantity sources are propagated by subtraction, not assumed
        independent. Masked rows retain nominal values but are not active.

    Notes
    -----
    Compare the already evaluated finite fields, not implicitly harmonised
    coefficients. The model GM, radius and band may differ; no unreported
    truncation or model alignment is performed. This is a vector-component
    difference, not a difference of gravity magnitudes. The grids expose
    gravitational potential only, not rotating potential. No datum
    transformation or inferred coefficient covariance.

    Examples
    --------
    >>> from thegeodesy.numerics import Harmonics
    >>> from pygeoid.models import GlobalGravityModel
    >>> m = GlobalGravityModel(
    ...     name="A", body="Earth", frame="F", tide_system="zero-tide",
    ...     gm=4*u.m**3/u.s**2, radius=2*u.m, coefficients=Harmonics([1],[0]))
    >>> e = Ellipsoid("sphere", "Earth", 2*u.m, 0)
    >>> kw = dict(ellipsoid=e, frame="F", epoch=Epoch(2451545, scale="tt"),
    ...           tide_system="zero-tide", mask=[[False]])
    >>> a = m.evaluate_grid([0]*u.deg, [0]*u.deg, 0*u.m, **kw)
    >>> _grid_difference(a, a).gravitational_potential.nominal.magnitude.tolist()
    [[0.0]]
    """
    if not isinstance(left, _GridEvaluation) or not isinstance(right, _GridEvaluation):
        raise TypeError("Expected two evaluated grids")
    a, ma, spin_a = _geometry(left)
    b, mb, spin_b = _geometry(right)
    if (
        left.ellipsoid != right.ellipsoid
        or left.model.body != right.model.body
        or left.frame != right.frame
        or left.epoch != right.epoch
        or left.tide_system != right.tide_system
        or not all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    ):
        raise ValueError("Grids do not share identical ordered physical support")
    if (spin_a is None) != (spin_b is None) or (
        spin_a is not None and spin_a != spin_b
    ):
        raise ValueError("Incompatible grid spin declarations")
    mask = np.logical_or(ma, mb)
    mask.flags.writeable = False
    shape = mask.shape

    def difference(x, y, unit):
        for v in (x, y):
            if (
                not isinstance(v, _GridSamples)
                or v.shape != shape
                or not isinstance(v.values, Quantity)
                or v.values.nominal.shape != (mask.size,)
            ):
                raise ValueError("Invalid grid result dimensions")
        value = x.values.to(unit) - y.values.to(unit)
        if not np.isfinite(value.nominal.magnitude).all():
            raise ValueError("Unrepresentable grid difference")
        return _GridSamples(value, shape)

    def vector(x, y):
        if len(x) != 3 or len(y) != 3:
            raise ValueError("Expected north, east and down components")
        return tuple(difference(v, w, u.m / u.s**2) for v, w in zip(x, y, strict=True))

    return _GridDifference(
        left,
        right,
        mask,
        difference(
            left.gravitational_potential, right.gravitational_potential, u.m**2 / u.s**2
        ),
        vector(left.gravitational_acceleration, right.gravitational_acceleration),
        vector(left.centrifugal_acceleration, right.centrifugal_acceleration),
        vector(left.total_acceleration, right.total_acceleration),
    )
