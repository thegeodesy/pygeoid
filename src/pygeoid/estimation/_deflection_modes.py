"""First-order signed responses of finite upward-plumb angles."""

from collections.abc import Mapping
from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in

from pygeoid.models._gravity import _ids
from pygeoid.models._plumb_angles import _plumb_angles

_ACCELERATION = u.m / u.s**2
_ANGLES = ("north", "east", "total", "azimuth")


class _DeflectionModes(NamedTuple):
    ids: tuple[str, ...]
    sources: tuple[str, ...]
    missing: np.ndarray
    channels: tuple[str, ...]
    angles: u.Quantity
    angle_missing: np.ndarray
    responses: dict[str, u.Quantity]
    response_missing: np.ndarray


def _vectors(value, ids, missing):
    raw = magnitude_in(value, _ACCELERATION)
    array = np.asarray(raw)
    if (
        np.ma.isMaskedArray(raw)
        or array.dtype.kind not in "fiu"
        or array.shape != (len(ids), 3)
        or not np.isfinite(array[~missing]).all()
    ):
        raise ValueError("Require real NED accelerations with explicit support")
    with np.errstate(over="ignore", invalid="ignore"):
        result = array.astype(float)
    if not np.isfinite(result[~missing]).all():
        raise ValueError("Unrepresentable NED acceleration")
    return result


def _projected(horizontal, down, axis):
    """Dimensionless weights and physical divisor for atan2(-h,d)."""
    scale = max(abs(horizontal), down)
    h, d = horizontal / scale, down / scale
    den = h * h + d * d
    weight = np.zeros(3)
    weight[axis], weight[2] = -d / den, h / den
    return weight, scale


def _response(weight, scale, mode):
    """Apply signed source components before restoring their binary scale."""
    active = (weight != 0) & (mode != 0)
    if not active.any():
        return 0.0
    w, we = np.frexp(weight[active])
    m, me = np.frexp(mode[active])
    divisor, de = np.frexp(scale)
    exponent = we + me - de
    common = exponent.max()
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        aligned = np.ldexp((w * m) / divisor, exponent - common)
        return np.ldexp(aligned.sum(), common)


def _deflection_modes(ids, gravity_ned, *, modes, missing, angular_unit):
    """Propagate signed modes through the existing finite plumb convention.

    Parameters
    ----------
    ids : sequence of str
        Ordered evaluation identities, distinct even for repeated locations.
    gravity_ned : pint.Quantity
        Nominal signed acceleration in north, east, down axes (n, 3).
        Use the same declared geodetic basis, including polar meridians,
        for all corresponding modes.
    modes : mapping
        Each nonempty source label maps to (IDs, signed acceleration
        response), a quantity of shape (n, 3) in acceleration units.
        IDs must match the nominal order. Responses refer to a unit
        perturbation of that source, with shared labels retained.
    missing : array-like of bool
        Explicit input mask, one flag per site. Masked magnitudes do not
        contribute to angular results or uncertainty.
    angular_unit : pint.Unit
        Radians or arcseconds, as in the existing labelled plumb helper.

    Returns
    -------
    _DeflectionModes
        Original site and source IDs, input mask, channel order (north,
        east, total, azimuth), angles and signed response arrays in the
        requested angular unit, each with shape (n, 4). angle_missing and
        response_missing distinguish unavailable values from zero. Non-
        downward unmasked rows remain in the original support but have no
        defined finite plumb angles. Missing entries are represented by NaN
        in addition to explicit masks.

    Notes
    -----
    The projected north and east angles and total tilt use the existing
    finite convention (upward plumb, opposite the acceleration). Azimuth
    of the horizontal upward plumb is clockwise from geodetic north,
    represented in [-pi, pi). Its signed response is a local circular
    differential, not the derivative of a discontinuous wrapped number.
    At a vertical plumb the nominal total tilt is zero, its general
    differential is undefined and horizontal azimuth has no value.
    The projected north and east differentials remain defined.
    No covariance between source labels, Gaussianity, basis rotation or
    correction is inferred. The caller supplies modes in the same NED
    basis with any basis-motion effects already included.

    Examples
    --------
    >>> result = _deflection_modes(
    ...     ("p",), [[0, 0, 10]]*_ACCELERATION,
    ...     modes={"tilt": (("p",), [[1, 0, 0]]*_ACCELERATION)},
    ...     missing=[False], angular_unit=u.rad)
    >>> result.responses["tilt"].magnitude[0, :2].tolist()
    [-0.1, 0.0]
    >>> result.response_missing[0].tolist()
    [False, False, True, True]
    """
    if angular_unit not in (u.rad, u.arcsecond):
        raise ValueError("Expected radians or arcseconds")
    ids = _ids(ids)
    mask = np.asarray(missing)
    if np.ma.isMaskedArray(missing) or mask.dtype != bool or mask.shape != (len(ids),):
        raise ValueError("Require one explicit Boolean mask per site")
    gravity = _vectors(gravity_ned, ids, mask)
    if not isinstance(modes, Mapping) or not modes:
        raise ValueError("Require explicit signed source modes")
    source_ids = _ids(tuple(modes))
    deltas = {}
    for key, (labels, values) in modes.items():
        if _ids(labels) != ids:
            raise ValueError("Mismatched mode IDs")
        deltas[key] = _vectors(values, ids, mask)

    shape = (len(ids), len(_ANGLES))
    angles = np.full(shape, np.nan)
    available = np.zeros(shape, dtype=bool)
    differentiable = available.copy()
    responses = {key: np.full(shape, np.nan) for key in source_ids}
    for i, (n, e, d) in enumerate(gravity):
        if mask[i] or d <= 0:
            continue
        plumb = _plumb_angles(gravity[i] * _ACCELERATION)
        angles[i, :3] = [
            value.m_as(u.rad) for value in (plumb.north, plumb.east, plumb.total)
        ]
        available[i, :3] = True
        jacobian = [_projected(n, d, 0), _projected(e, d, 1)]
        hs = max(abs(n), abs(e))
        if hs:
            hn, he = n / hs, e / hs
            radius = np.hypot(hn, he)
            scale = max(hs, d)
            h, z = (hs / scale) * radius, d / scale
            den = h * h + z * z
            jacobian.extend(
                (
                    (np.array([z * hn / radius, z * he / radius, -h]) / den, scale),
                    (np.array([-he, hn, 0.0]) / (radius * radius), hs),
                )
            )
            azimuth = np.arctan2(-e, -n)
            angles[i, 3] = -np.pi if azimuth == np.pi else azimuth
            available[i, 3] = True
        differentiable[i, : len(jacobian)] = True
        for key, delta in deltas.items():
            for j, (weight, scale) in enumerate(jacobian):
                responses[key][i, j] = _response(weight, scale, delta[i])

    def convert(values, supported):
        result = (values * u.rad).to(angular_unit)
        if not np.isfinite(result.magnitude[supported]).all():
            raise ValueError("Unrepresentable angular value or mode")
        return result

    return _DeflectionModes(
        ids,
        source_ids,
        mask.copy(),
        _ANGLES,
        convert(angles, available),
        ~available,
        {key: convert(values, differentiable) for key, values in responses.items()},
        ~differentiable,
    )
