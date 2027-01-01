"""Explicit opt-in ring dispatch, with the ordinary paired fallback."""

import numpy as np
from thegeodesy import gravity, u
from thegeodesy.metrology import magnitude_in
from thegeodesy.referencing import Epoch

from ._rectangular_field import _rectangular_field


def _regular_sampling(
    model,
    latitude,
    longitude,
    height,
    *,
    opt_in,
    ellipsoid,
    frame,
    epoch,
    tide_system,
    mask,
    block_size,
):
    """Yield tagged ring or paired blocks; never infer a missing convention."""
    if type(block_size) is not int or block_size < 1:
        raise ValueError("Expected positive block size")
    if type(opt_in) is not bool:
        raise ValueError("Explicit opt-in required")

    def paired():
        for ids, result, missing in _rectangular_field(
            model,
            latitude,
            longitude,
            height,
            ellipsoid=ellipsoid,
            frame=frame,
            epoch=epoch,
            tide_system=tide_system,
            mask=mask,
            block_size=block_size,
        ):
            yield "paired", ids, result, missing

    if (
        not opt_in
        or not hasattr(gravity, "evaluate_harmonic_rings")
        or np.ndim(height.magnitude) != 0
        or np.ma.is_masked(mask)
        or np.asarray(mask).dtype != bool
        or np.any(mask)
    ):
        yield from paired()
        return
    from thegeodesy.numerics import longitude_count

    if (
        model.frame is None
        or model.frame != frame
        or model.body != ellipsoid.body
        or tide_system is None
        or model.tide_system != tide_system
        or not isinstance(epoch, Epoch)
        or any(np.ma.is_masked(x.magnitude) for x in (latitude, longitude, height))
        or np.ndim(latitude.magnitude) != 1
        or np.ndim(longitude.magnitude) != 1
        or not len(latitude)
        or not len(longitude)
        or np.shape(mask) != (len(latitude), len(longitude))
    ):
        raise ValueError("Incompatible ring conventions")
    if len(longitude) > block_size:
        yield from paired()
        return
    try:
        longitude_count(magnitude_in(longitude, u.rad))
    except ValueError:
        yield from paired()
        return
    for i, y in enumerate(latitude):
        result = gravity.evaluate_harmonic_rings(
            model.coefficients,
            y[None],
            longitude,
            height,
            ellipsoid=ellipsoid,
            gm=model.gm,
            reference_radius=model.radius,
            block_size=1,
        )
        ids = np.arange(i * len(longitude), (i + 1) * len(longitude))
        yield "ring", ids, result, np.zeros(len(ids), bool)


def _radial_ring_sampling(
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
    block_size,
):
    """Yield (row IDs, outward radial derivative, radial curvature) per ring.

    Longitudes must describe a complete, uniform eastward circle, with an
    optional repeated seam. Ellipsoidal height is scalar or one per latitude
    ring; axial symmetry gives exactly one geocentric radius per ring.
    The outputs are dV/dr (m/s², negative for a positive monopole) and
    d²V/dr² (s⁻²). These are gravitational derivatives at fixed geocentric
    angles, not normal derivatives, gravity magnitudes or centrifugal terms.
    The caller is responsible for exterior validity of the harmonic model.

    No paired fallback is possible here. Unsupported/masked geometries and
    inconsistent conventions raise ValueError. To use the published minimum
    release grid synthesis on underresolved circles, form a resolving
    equally spaced circle containing all original meridians and retain only
    their samples. This is evaluation, not inversion or low-pass filtering.
    """
    from thegeodesy.geometry import geodetic_to_geocentric
    from thegeodesy.numerics import Harmonics, grid_synthesis, longitude_count

    from ._radial_terms import _radial_terms

    if type(block_size) is not int or block_size < 1:
        raise ValueError("Expected positive block size")
    if (
        model.frame is None
        or model.frame != frame
        or model.body != ellipsoid.body
        or tide_system is None
        or model.tide_system != tide_system
        or not isinstance(epoch, Epoch)
        or epoch.shape
        or any(np.ma.is_masked(x.magnitude) for x in (latitude, longitude, height))
        or np.ndim(latitude.magnitude) != 1
        or np.ndim(longitude.magnitude) != 1
        or not len(latitude)
        or not len(longitude)
        or len(longitude) > block_size
        or np.shape(height.magnitude) not in ((), (len(latitude),))
        or np.ma.is_masked(mask)
        or np.asarray(mask).dtype != bool
        or np.any(mask)
        or np.shape(mask) != (len(latitude), len(longitude))
    ):
        raise ValueError("Unsupported radial ring geometry or conventions")

    lon = magnitude_in(longitude, u.rad)
    count = longitude_count(lon)
    degree = np.arange(model.degree + 1)
    packed_degree = np.repeat(degree, degree + 1)
    # The older grid_synthesis requires at least 2L+1 distinct samples.
    stride = max(1, (2 * model.degree + count) // count)
    if stride == 1:
        ring_lon = lon
        take = slice(None)
    else:
        full_count = stride * count
        ring_lon = lon[0] + np.arange(full_count) * (2 * np.pi / full_count)
        take = (np.arange(len(lon)) * stride) % full_count

    for i, y in enumerate(latitude):
        h = height if not np.ndim(height.magnitude) else height[i]
        site = geodetic_to_geocentric(y, longitude[0], h, ellipsoid=ellipsoid)
        r = site.radius
        potential = (
            model.gm
            / r
            * gravity.radial_factors(model.degree, r, reference_radius=model.radius)
        )
        d, dd = _radial_terms(degree, potential, r)
        rows = []
        for terms, unit in ((d, u.m / u.s**2), (dd, u.s**-2)):
            weight = magnitude_in(terms, unit)[packed_degree]
            with np.errstate(over="raise", invalid="raise"):
                coefficients = Harmonics(
                    model.coefficients.cosine * weight,
                    model.coefficients.sine * weight,
                )
            values = grid_synthesis(
                coefficients,
                magnitude_in(site.latitude, u.rad)[None],
                ring_lon,
                block_size=1,
            )[0, take]
            if not np.isfinite(values).all():
                raise FloatingPointError("Nonfinite radial ring result")
            rows.append(values * unit)
        ids = np.arange(i * len(longitude), (i + 1) * len(longitude))
        yield ids, *rows
