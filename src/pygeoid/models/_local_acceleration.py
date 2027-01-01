"""Signed gravitational and centrifugal acceleration in local NED axes."""

from collections.abc import Mapping
from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.geometry import LocalFrame
from thegeodesy.gravity import centrifugal
from thegeodesy.metrology import Quantity, magnitude_in

from ._site_field import _site_field


def _local_acceleration(
    model, sites, *, omega, tide_system, mask, pole_longitudes, block_size=64
):
    """Return labelled gravitational, centrifugal and total NED vectors.

    Supply the NED meridian for each polar site in pole_longitudes.
    The returned nominal vectors use the geodetic normal.
    """
    sample, missing = _site_field(
        model, sites, tide_system=tide_system, mask=mask, block_size=block_size
    )
    return _project_acceleration(
        sample,
        missing,
        sites,
        body=model.body,
        omega=omega,
        pole_longitudes=pole_longitudes,
    )


def _project_acceleration(
    sample, missing, sites, *, body, omega, pole_longitudes, measured=False
):
    """Project one existing field evaluation and its centrifugal term."""
    spin = centrifugal(sites, omega, body=body)
    return _project_vectors(
        _components(sample.field, measured),
        _components(spin, measured),
        missing,
        sites,
        pole_longitudes,
        measured=measured,
    )


def _components(field, measured=False):
    components = field.gradient.components
    if measured and any(x.values.responses for x in components):
        return [
            Quantity.stack(x.values[i] for x in components)
            for i in range(len(components[0].ids))
        ]
    return np.column_stack(
        [x.values.nominal.m_as(u.m / u.s**2) for x in components]
    ) * (u.m / u.s**2)


def _project_vectors(g, c, missing, sites, pole_longitudes, *, measured=False):
    rows = []
    for i, key in enumerate(sites.ids):
        pos = sites.points[key].position
        frame = LocalFrame(pos, axes="NED", pole_longitude=pole_longitudes.get(key))
        grav = frame.rotate(g[i])
        rotation = frame.rotate(c[i])
        if not measured:
            grav, rotation = grav.nominal, rotation.nominal
        rows.append((key, bool(missing[i]), grav, rotation, grav + rotation))
    return tuple(rows)


class _GravityRow(NamedTuple):
    site: str
    missing: bool
    gravitational: u.Quantity
    centrifugal: u.Quantity
    total: u.Quantity
    potential: u.Quantity
    magnitude: u.Quantity
    direction: np.ndarray | None


def _total_gravity(sample, missing, sites, *, body, omega, pole_longitudes):
    """Compose nominal gravity from existing gravitational samples.

    Omega is a constant exact three-component rotation vector in the
    sites' body-fixed Cartesian frame, in angle per time units. Direction
    is the unit acceleration vector in geodetic NED, or None at zero
    magnitude. The input gravitational samples and masks are not modified.
    """
    if (
        sample.field.samples.sites is not sites
        or sample.field.gradient.frame != sites.frame
        or np.ma.is_masked(missing)
        or np.asarray(missing).dtype != bool
        or not np.array_equal(missing, sample.field.samples.rows.mask)
        or not isinstance(pole_longitudes, Mapping)
        or set(pole_longitudes) - set(sites.ids)
    ):
        raise ValueError("Require original gravitational sites, mask and meridians")
    raw = magnitude_in(omega, u.rad / u.s)
    w = np.asarray(raw)
    if (
        body != sites.body
        or omega.to_base_units().units != u.rad / u.s
        or np.ma.is_masked(raw)
        or w.shape != (3,)
        or w.dtype.kind not in "fiu"
        or not np.isfinite(w).all()
    ):
        raise ValueError("Expected a finite body-fixed rotation vector")
    positions = np.array(
        [sites.points[k].position.xyz.nominal.m_as(u.m) for k in sites.ids]
    )
    cross = np.cross(w, positions)
    spin_potential = np.sum(cross**2, axis=1) / 2
    spin_acceleration = -np.cross(w, cross)
    potential = sample.field.samples.rows.values.nominal.m_as(u.m**2 / u.s**2)
    rows = _project_vectors(
        _components(sample.field),
        spin_acceleration * (u.m / u.s**2),
        missing,
        sites,
        pole_longitudes,
    )
    result = []
    for i, (key, masked, grav, spin, total) in enumerate(rows):
        v = total.m_as(u.m / u.s**2)
        norm = np.hypot.reduce(v)
        W = potential[i] + spin_potential[i]
        if not np.isfinite(norm) or not np.isfinite(W):
            raise ValueError("Unrepresentable gravity")
        result.append(
            _GravityRow(
                key,
                masked,
                grav,
                spin,
                total,
                W * u.m**2 / u.s**2,
                norm * u.m / u.s**2,
                v / norm if norm else None,
            )
        )
    return tuple(result)
