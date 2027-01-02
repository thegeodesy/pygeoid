"""Compare labelled physical and normal acceleration vectors in common axes."""

from collections.abc import Mapping
from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.fields import FieldSites, VectorSamples
from thegeodesy.geometry import LocalFrame
from thegeodesy.metrology import Quantity, propagate

_ACCELERATION = u.m / u.s**2


class _ResidualAccelerationRow(NamedTuple):
    id: str
    missing: bool
    norm_difference: Quantity | None
    norm_status: str
    direction: Quantity | None


class _ReferenceVectorComparison(NamedTuple):
    physical_cartesian: VectorSamples
    normal_cartesian: VectorSamples
    vector_residual: VectorSamples
    rows: tuple[_ResidualAccelerationRow, ...]


def _cartesian(samples, ids, meridians):
    if samples.sites.frame in ("NED", "ENU"):
        raise ValueError("Cartesian frame name is ambiguous with a local basis")
    if meridians is None:
        meridians = {}
    if (
        not isinstance(meridians, Mapping)
        or set(meridians) - set(ids)
        or any(value is None for value in meridians.values())
    ):
        raise ValueError("Expected explicit meridians keyed by evaluation identity")
    sites = samples.sites
    if sites.ids != ids:
        sites = FieldSites({key: sites.points[key] for key in ids})
    if samples.frame == samples.sites.frame:
        if meridians:
            raise ValueError("Cartesian components do not use local meridians")
    elif samples.frame not in ("NED", "ENU"):
        raise ValueError("Expected body-fixed Cartesian or a declared NED/ENU basis")
    index = {key: i for i, key in enumerate(samples.sites.ids)}
    values, mask = [], []
    for key in ids:
        i = index[key]
        vector = Quantity.stack(
            c.values[i].to(_ACCELERATION) for c in samples.components
        )
        if samples.frame != samples.sites.frame:
            frame = LocalFrame(
                sites.points[key].position,
                axes=samples.frame,
                pole_longitude=meridians.get(key),
            )
            vector = frame.rotate(vector, inverse=True)
        values.append(vector)
        mask.append(samples.components[0].mask[i])
    components = tuple(
        ObservationVector(ids, Quantity.stack(v[j] for v in values), mask)
        for j in range(3)
    )
    return VectorSamples(sites, components, sites.frame), values


def _norm(vector):
    value = vector.nominal.m_as(_ACCELERATION)
    length = np.hypot.reduce(value)
    if not np.isfinite(length):
        raise ValueError("Unrepresentable acceleration norm")
    if not length:
        if vector.responses:
            return None
        return Quantity.exact(0 * _ACCELERATION)
    return propagate(length * _ACCELERATION, (vector, (value / length)[None, :]))


def _direction(vector):
    value = vector.nominal.m_as(_ACCELERATION)
    length = np.hypot.reduce(value)
    if not np.isfinite(length):
        raise ValueError("Unrepresentable residual direction")
    if not length:
        return None
    direction = value / length
    if not vector.responses:
        return Quantity.exact(direction * u.dimensionless)
    derivative = (np.eye(3) - np.outer(direction, direction)) / length
    return propagate(direction * u.dimensionless, (vector, derivative))


def _reference_vectors(
    physical, normal, *, physical_pole_longitudes=None, normal_pole_longitudes=None
):
    """Return signed physical-minus-normal residuals at matched sites.

    The supplied VectorSamples must share labelled nominal Cartesian
    positions, body, reference ellipsoid, coordinate frame and epoch.
    Each vector uses the site's Cartesian frame or a declared NED/ENU
    basis with its own polar meridians. Inverse LocalFrame rotations
    propagate signed component and coordinate responses. Normal rows
    are aligned to physical ID order, not matched by station name.

    Return the aligned Cartesian operands, vector residual (m/s²) and
    rows containing the signed difference of magnitudes (not residual
    magnitude), status and residual unit-vector direction in Cartesian
    order. Jointly masked rows have no scalar diagnostic or direction.
    At an uncertain zero operand the norm derivative is undefined: the
    norm difference is None with singular status. Zero residual has no
    direction, even when its component uncertainties are available.
    """
    if not isinstance(physical, VectorSamples) or not isinstance(normal, VectorSamples):
        raise TypeError("Expected labelled vector samples")
    ids = physical.sites.ids
    if set(ids) != set(normal.sites.ids):
        raise ValueError("Expected matching evaluation identities")
    for key in ids:
        left, right = physical.sites.points[key], normal.sites.points[key]
        a, b = left.position, right.position
        if (
            left.id != right.id
            or a.frame != b.frame
            or a.ellipsoid != b.ellipsoid
            or a.epoch != b.epoch
            or not np.array_equal(a.xyz.nominal.m_as(u.m), b.xyz.nominal.m_as(u.m))
        ):
            raise ValueError(
                "Expected matching site positions, identities and conventions"
            )

    p, pv = _cartesian(physical, ids, physical_pole_longitudes)
    n, nv = _cartesian(normal, ids, normal_pole_longitudes)
    mask = np.asarray(p.components[0].mask) | np.asarray(n.components[0].mask)
    delta = [a - b for a, b in zip(pv, nv, strict=True)]
    residual = VectorSamples(
        p.sites,
        tuple(
            ObservationVector(ids, Quantity.stack(v[j] for v in delta), mask)
            for j in range(3)
        ),
        p.frame,
    )
    rows = []
    for key, missing, a, b, v in zip(ids, mask, pv, nv, delta, strict=True):
        if missing:
            rows.append(_ResidualAccelerationRow(key, True, None, "missing", None))
            continue
        g, gamma = _norm(a), _norm(b)
        difference = None if g is None or gamma is None else g - gamma
        rows.append(
            _ResidualAccelerationRow(
                key,
                False,
                difference,
                "singular norm" if difference is None else "available",
                _direction(v),
            )
        )
    return _ReferenceVectorComparison(p, n, residual, tuple(rows))
