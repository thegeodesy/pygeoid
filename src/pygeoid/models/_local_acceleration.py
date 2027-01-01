"""Signed gravitational and centrifugal acceleration in local NED axes."""

import numpy as np
from thegeodesy import u
from thegeodesy.geometry import LocalFrame
from thegeodesy.gravity import centrifugal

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
    spin = centrifugal(sites, omega, body=model.body)
    unit = u.m / u.s**2

    def components(field):
        return np.column_stack(
            [x.values.nominal.m_as(unit) for x in field.gradient.components]
        )

    g, c = components(sample.field), components(spin)
    rows = []
    for i, key in enumerate(sites.ids):
        pos = sites.points[key].position
        frame = LocalFrame(pos, axes="NED", pole_longitude=pole_longitudes.get(key))
        grav = frame.rotate(g[i] * unit).nominal
        rotation = frame.rotate(c[i] * unit).nominal
        rows.append((key, bool(missing[i]), grav, rotation, grav + rotation))
    return tuple(rows)
