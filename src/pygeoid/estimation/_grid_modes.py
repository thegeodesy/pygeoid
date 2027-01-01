"""Bounded linear gravitational responses on an explicitly labelled grid."""

from collections.abc import Mapping
from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid, geodetic_to_geocentric
from thegeodesy.metrology import magnitude_in
from thegeodesy.referencing import Epoch

from pygeoid.models import GravityModel, evaluate_model
from pygeoid.models._gravity import _ids


class _GridModeBlock(NamedTuple):
    shape: tuple[int, int]
    ids: tuple[str, ...]
    row: np.ndarray
    column: np.ndarray
    latitude: u.Quantity
    longitude: u.Quantity
    height: u.Quantity
    radius: u.Quantity
    ellipsoid: Ellipsoid
    frame: str
    epoch: Epoch
    tide_system: str
    source_ids: tuple[str, ...]
    missing: np.ndarray
    potential: u.Quantity
    inward: u.Quantity
    cartesian: u.Quantity


def _coordinates(value, unit):
    raw = magnitude_in(value, unit)
    if (
        np.ma.is_masked(raw)
        or np.asarray(raw).dtype.kind not in "fiu"
        or not np.isfinite(raw).all()
    ):
        raise ValueError("Expected finite unmasked real grid coordinates")
    converted = np.asarray(raw, dtype=float)
    if not np.isfinite(converted).all():
        raise ValueError("Unrepresentable grid coordinates")
    return converted


def _grid_modes(
    modes,
    latitude,
    longitude,
    height,
    *,
    source_ids,
    ellipsoid,
    frame,
    epoch,
    tide_system,
    mask,
    block_size,
):
    """Yield signed gravitational response blocks on fixed grid nodes.

    Parameters
    ----------
    modes : mapping of str to GravityModel
        One signed coefficient perturbation field for each source, in a
        common fully normalised, phase-free basis, GM, expansion radius,
        body, frame, tide system and degree band. Absence is not zero;
        supply explicit zero coefficients for a zero response. Each mode
        is already scaled to its declared source direction; no marginal
        coefficient errors belong on these perturbation models.
    latitude, longitude : pint.Quantity
        One-dimensional geodetic latitude and east-longitude axes. Keep
        their supplied order and repeated seam; no resampling is done.
    height : pint.Quantity
        Scalar or rectangular array of ellipsoidal heights.
    source_ids : sequence of str
        Ordered unique source labels, exactly matching the mode mapping.
    ellipsoid, frame, epoch, tide_system
        Explicit grid reference geometry and known physical conventions.
        The scalar epoch is retained, not used for time propagation.
    mask : array-like of bool
        True omits a node; the original row and column remain labelled.
    block_size : int
        Positive maximum number of paired nodes in a returned block.

    Yields
    ------
    _GridModeBlock
        Grid shape, row-major IDs, axis indices and paired coordinates
        (latitude/longitude in their supplied units, height/radius in
        metres), reference conventions and ordered source IDs.
        Potential in m²/s² and inward radial acceleration in m/s² have
        shape (nodes, sources). Body-fixed Cartesian acceleration in
        m/s² has shape (nodes, sources, 3), final axes x, y, z.
        Omitted rows contain NaN, with a separate Boolean mask.

    Notes
    -----
    Use the existing geodetic coordinate conversion and paired harmonic
    model evaluator, without spin, reference-field subtraction, or
    nonlinear acceleration magnitude. In particular an exactly zero mode
    or zero gradient is a valid linear response. Inward is positive
    towards the body centre, not the geodetic down component. The
    exterior finite series is evaluated on the declared surface; the
    caller is responsible for physical convergence. No source
    independence, covariance, or missing coefficient support is inferred.
    Each block contains only its own node arrays and signed source
    responses; no complete mesh or coefficient covariance is assembled.

    Examples
    --------
    >>> from thegeodesy.numerics import Harmonics
    >>> m = GravityModel(name="signed", body="Earth", frame="F",
    ...     tide_system="zero-tide", gm=4*u.m**3/u.s**2, radius=2*u.m,
    ...     coefficients=Harmonics([-1], [0]))
    >>> block, = _grid_modes({"s": m}, [0]*u.deg, [0]*u.deg, 0*u.m,
    ...     source_ids=("s",), ellipsoid=Ellipsoid("S", "Earth", 2*u.m, 0),
    ...     frame="F", epoch=Epoch(2451545, scale="tt"),
    ...     tide_system="zero-tide", mask=[[False]], block_size=1)
    >>> block.potential.m_as(u.m**2/u.s**2).tolist()
    [[-2.0]]
    >>> block.inward.m_as(u.m/u.s**2).tolist()
    [[-1.0]]
    """
    if np.ma.is_masked(source_ids):
        raise ValueError("Expected explicit ordered source identities")
    sources = _ids(source_ids)
    if not isinstance(modes, Mapping) or set(modes) != set(sources):
        raise ValueError("Require exactly one signed model per source")
    if (
        not isinstance(ellipsoid, Ellipsoid)
        or not isinstance(epoch, Epoch)
        or epoch.shape != ()
        or not isinstance(frame, str)
        or not frame.strip()
        or tide_system not in ("zero-tide", "mean-tide", "tide-free")
    ):
        raise ValueError("Explicit scalar grid and physical conventions required")
    models = tuple(modes[key] for key in sources)
    for model in models:
        if (
            not isinstance(model, GravityModel)
            or model.body != ellipsoid.body
            or model.frame != frame
            or model.tide_system != tide_system
            or model.errors
            or model.degree > 2190
        ):
            raise ValueError("Incompatible signed mode or physical convention")
    first = models[0]
    if any(
        (m.gm, m.radius, m.first_degree, m.degree)
        != (first.gm, first.radius, first.first_degree, first.degree)
        for m in models[1:]
    ):
        raise ValueError("Signed modes must use the same coefficient basis")

    y, x = _coordinates(latitude, u.deg), _coordinates(longitude, u.deg)
    h = _coordinates(height, u.m)
    shape = (y.size, x.size)
    if (
        y.ndim != 1
        or x.ndim != 1
        or not all(shape)
        or np.any(abs(y) > 90)
        or h.shape not in ((), shape)
        or type(block_size) is not int
        or block_size < 1
        or np.ma.is_masked(mask)
    ):
        raise ValueError("Invalid rectangular grid geometry or block size")
    flags = np.asarray(mask)
    if flags.shape != shape or flags.dtype != bool:
        raise ValueError("Expected explicit Boolean grid mask")

    potential_unit = u.m**2 / u.s**2
    acceleration_unit = u.m / u.s**2
    count = shape[0] * shape[1]
    for start in range(0, count, block_size):
        index = np.arange(start, min(start + block_size, count))
        row, column = np.divmod(index, shape[1])
        ht = np.full(index.shape, h) if h.ndim == 0 else h[row, column]
        phi, lam = latitude[row], longitude[column]
        geometry = geodetic_to_geocentric(phi, lam, ht * u.m, ellipsoid=ellipsoid)
        r = geometry.radius.m_as(u.m)
        if not np.isfinite(r).all() or np.any(r <= 0):
            raise ValueError("Invalid geocentric grid radius")
        missing = flags[row, column]
        active = ~missing
        potential = np.full((len(index), len(sources)), np.nan)
        inward = np.full_like(potential, np.nan)
        cartesian = np.full((*potential.shape, 3), np.nan)
        if active.any():
            for j, model in enumerate(models):
                field = evaluate_model(
                    model,
                    geometry.latitude[active],
                    geometry.longitude[active],
                    geometry.radius[active],
                    block_size=block_size,
                ).harmonics
                potential[active, j] = field.field.potential.m_as(potential_unit)
                inward[active, j] = -field.field.outward.m_as(acceleration_unit)
                cartesian[active, j] = field.cartesian.m_as(acceleration_unit)
            if not all(
                np.isfinite(a[active]).all() for a in (potential, inward, cartesian)
            ):
                raise ValueError("Nonfinite signed grid response")
        yield _GridModeBlock(
            shape,
            tuple(map(str, index)),
            row,
            column,
            phi,
            lam,
            ht * u.m,
            geometry.radius,
            ellipsoid,
            frame,
            epoch,
            tide_system,
            sources,
            missing,
            potential * potential_unit,
            inward * acceleration_unit,
            cartesian * acceleration_unit,
        )
