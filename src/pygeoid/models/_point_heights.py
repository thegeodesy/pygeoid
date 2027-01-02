"""Linear Bruns ratios on explicitly chosen labelled supports."""

from collections.abc import Mapping
from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.fields import FieldSites, ScalarSamples
from thegeodesy.geometry import Position, Site

from ._normal_difference import _normal_difference, _NormalDifference, _same_position
from ._reference_settings import GravityReference


class _PointHeights(NamedTuple):
    requested_sites: FieldSites
    at_zero: bool
    residual: _NormalDifference
    effective_height: ObservationVector
    normal_gravity: ObservationVector
    disturbing: ObservationVector
    datum: ObservationVector
    total: ObservationVector


def _on_ellipsoid(sites, pole_longitudes):
    points = {}
    for key, site in sites.points.items():
        p = site.position
        g = p.geodetic
        longitude = pole_longitudes.get(key, g.longitude)
        points[key] = Site(
            site.id,
            Position.from_geodetic(
                g.latitude,
                longitude,
                0 * u.m,
                ellipsoid=p.ellipsoid,
                frame=p.frame,
                epoch=p.epoch,
            ),
        )
    return FieldSites(points)


def _point_heights(
    model,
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
    normal,
    normal_gravity,
    block_size,
):
    if not isinstance(reference, GravityReference) or not isinstance(sites, FieldSites):
        raise TypeError("Expected labelled sites and a declared GravityReference")
    if type(at_zero) is not bool:
        raise ValueError("Specify the evaluation height or the ellipsoid explicitly")
    if model.first_degree != 0:
        raise ValueError("Explicit complete degree-zero support required")
    # At zero a supplied meridian must not move an ordinary point.
    # The existing site evaluation checks the meridians at effective sites.
    if (
        not isinstance(pole_longitudes, Mapping)
        or set(pole_longitudes) - set(sites.ids)
        or any(
            sites.points[k].position.xyz.nominal.m_as(u.m)[:2].any()
            for k in pole_longitudes
        )
    ):
        raise ValueError("Expected meridians for polar evaluation identities only")
    effective = _on_ellipsoid(sites, pole_longitudes) if at_zero else sites
    evaluation = model.evaluate_sites(
        effective,
        tide_system=reference.tide_system,
        mask=mask,
        pole_longitudes=pole_longitudes,
        omega=reference.omega,
        block_size=block_size,
    )
    residual = _normal_difference(
        evaluation,
        reference,
        include_zero_degree=include_zero_degree,
        include_datum=include_datum,
        datum=datum,
        w0=w0,
        normal=normal,
    )
    acceleration = u.m / u.s**2
    ids = evaluation.ids
    if normal_gravity is None:
        gamma = evaluation.normal_gravity(reference=reference)
    else:
        if (
            not isinstance(normal_gravity, ScalarSamples)
            or set(normal_gravity.sites.ids) != set(ids)
            or any(
                not _same_position(
                    effective.points[k].position,
                    normal_gravity.sites.points[k].position,
                )
                for k in ids
            )
        ):
            raise ValueError("Incompatible dated normal-gravity support")
        gamma = normal_gravity.rows.take(ids, require_all=True)
    g = gamma.values.to(acceleration)
    raw = g.nominal.magnitude
    if not np.isfinite(raw).all() or np.any(raw <= 0):
        raise ValueError("Normal gravity must be finite and positive")
    flags = tuple(np.logical_or(residual.total.mask, gamma.mask).tolist())

    def heights(rows):
        value = (rows.values / g).to(u.m)
        if not np.isfinite(value.nominal.magnitude).all():
            raise ValueError("Unrepresentable height anomaly")
        return ObservationVector(ids, value, flags)

    h = evaluation.ellipsoidal_height(at_zero=at_zero)
    return _PointHeights(
        sites,
        at_zero,
        residual,
        ObservationVector(ids, h.values, flags),
        ObservationVector(ids, g, flags),
        heights(residual.disturbing),
        heights(residual.datum),
        heights(residual.total),
    )
