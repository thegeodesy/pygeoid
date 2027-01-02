"""Compare already evaluated equivalent-water fields without harmonisation."""

from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in

from ._gravity import _ids
from ._model import _label
from ._water_support import _flags


class _WaterConvention(NamedTuple):
    body: str
    frame: str
    tide_system: str
    normalisation: str
    radius_metres: float
    mean_density_kg_m3: float
    density_kg_m3: float
    density_identity: str
    k_prime: tuple[float, ...]
    degree_zero: str
    degree_one: str
    grid_identity: str


class _WaterContrast(NamedTuple):
    reference_identity: str
    ids: tuple[str, ...]
    values: u.Quantity
    mask: np.ndarray
    observed_degrees: tuple[bool, ...]
    excluded_degrees: tuple[int, ...]
    missing_degrees: tuple[int, ...]
    convention: _WaterConvention


def _convention(
    *,
    body,
    frame,
    tide_system,
    normalisation,
    radius,
    mean_density,
    density,
    density_identity,
    k_prime,
    degree_zero,
    degree_one,
    grid_identity,
):
    for label in (body, frame, density_identity, grid_identity):
        _label(label)
    if (
        tide_system not in ("zero-tide", "mean-tide", "tide-free")
        or normalisation != "4pi"
        or degree_zero not in ("include", "exclude")
        or degree_one not in ("include", "exclude", "replace")
    ):
        raise ValueError("Explicit water convention required")

    def scalar(value, unit):
        raw = magnitude_in(value, unit)
        x = np.asarray(raw)
        if (
            np.ma.isMaskedArray(raw)
            or x.shape != ()
            or x.dtype.kind not in "fiu"
            or not np.isfinite(x)
            or x <= 0
        ):
            raise ValueError("Expected a positive scalar load constant")
        return float(x)

    raw = (
        magnitude_in(k_prime, u.dimensionless) if hasattr(k_prime, "units") else k_prime
    )
    k = np.asarray(raw)
    if (
        np.ma.isMaskedArray(raw)
        or k.ndim != 1
        or not k.size
        or k.size > 2191
        or k.dtype.kind not in "fiu"
        or not np.isfinite(k).all()
    ):
        raise ValueError("Invalid Love number sequence")
    return _WaterConvention(
        body,
        frame,
        tide_system,
        normalisation,
        scalar(radius, u.m),
        scalar(mean_density, u.kg / u.m**3),
        scalar(density, u.kg / u.m**3),
        density_identity,
        tuple(map(float, k)),
        degree_zero,
        degree_one,
        grid_identity,
    )


def _water_contrast(
    left, right, *, left_convention, right_convention, left_observed, right_observed
):
    """Subtract labelled equivalent-water heights, left minus right.

    Parameters
    ----------
    left, right : tuple
        Existing (reference identity, ordered cell IDs, metre quantity,
        missing-cell mask) field records. True means missing.
    left_convention, right_convention : mapping
        Explicit body, frame, tide_system, normalisation, radius,
        mean_density, density, density_identity, k_prime, degree_zero,
        degree_one and grid_identity declarations. Grid identity denotes
        the same ordered physical sampling, not merely matching shape.
        Love numbers cover the represented degree range exactly.
    left_observed, right_observed : array_like of bool
        One flag per degree in the represented band. Both fields must
        have been evaluated on equal degree support.

    Returns
    -------
    _WaterContrast
        Reference, ordered IDs, signed metre differences and union
        missing-cell mask and matched load conventions in SI units.
        Excluded and missing degrees remain distinct.

    Notes
    -----
    Unequal degree support cannot be reconciled from evaluated maps;
    evaluate again on explicitly matched coefficients before subtracting.
    No synthesis, fill, interpolation, uncertainty propagation or
    verification of the caller's grid and load provenance is performed.
    Equal incomplete support gives a contrast of that support only.

    Examples
    --------
    >>> kw = dict(body="Earth", frame="CE", tide_system="zero-tide",
    ...     normalisation="4pi", radius=2*u.m, mean_density=3*u.kg/u.m**3,
    ...     density=1*u.kg/u.m**3, density_identity="water",
    ...     k_prime=[0], degree_zero="include", degree_one="exclude",
    ...     grid_identity="sites")
    >>> a = ("ref", ("a",), [3]*u.m, [False])
    >>> b = ("ref", ("a",), [1]*u.m, [False])
    >>> result = _water_contrast(a, b, left_convention=kw,
    ...     right_convention=kw, left_observed=[True], right_observed=[True])
    >>> result.values.magnitude.tolist()
    [2.0]
    """
    a = _convention(**left_convention)
    b = _convention(**right_convention)
    if a != b:
        raise ValueError("Water load conventions differ")
    degree = len(a.k_prime) - 1
    flags = _flags(left_observed, degree)
    if not np.array_equal(flags, _flags(right_observed, degree)):
        raise ValueError("Unequal evaluated degree support")
    if not flags.any():
        raise ValueError("No observed degree support")
    excluded = tuple(
        n
        for n, policy in ((0, a.degree_zero), (1, a.degree_one))
        if n <= degree and policy == "exclude"
    )
    if any(flags[n] for n in excluded):
        raise ValueError("Excluded degree cannot be observed")
    if a.degree_zero == "include" and not flags[0]:
        raise ValueError("Included degree zero must be observed")
    if a.degree_one in ("include", "replace") and (degree < 1 or not flags[1]):
        raise ValueError("Included or replaced degree one must be observed")
    if any(flags[n] and a.k_prime[n] == -1 for n in range(degree + 1)):
        raise ValueError("Singular Love number on observed degree")

    def field(record):
        ref, ids, values, mask = record
        _label(ref)
        ids = _ids(ids)
        raw = magnitude_in(values, u.m)
        x = np.asarray(raw)
        m = np.asarray(mask)
        if (
            np.ma.isMaskedArray(raw)
            or np.ma.isMaskedArray(mask)
            or m.dtype != bool
            or x.dtype.kind not in "fiu"
            or x.shape != (len(ids),)
            or m.shape != x.shape
            or not np.isfinite(x[~m]).all()
        ):
            raise ValueError("Invalid labelled water field")
        return ref, ids, x.astype(float), m

    ref, ids, x, ma = field(left)
    other_ref, other_ids, y, mb = field(right)
    if ref != other_ref or ids != other_ids:
        raise ValueError("Water reference or ordered cell IDs differ")
    mask = ma | mb
    values = np.full(mask.shape, np.nan)
    with np.errstate(over="ignore", invalid="ignore"):
        values[~mask] = x[~mask] - y[~mask]
    if not np.isfinite(values[~mask]).all():
        raise ValueError("Unrepresentable water contrast")
    mask.flags.writeable = False
    return _WaterContrast(
        ref,
        ids,
        values * u.m,
        mask,
        tuple(map(bool, flags)),
        excluded,
        tuple(n for n in range(degree + 1) if not flags[n] and n not in excluded),
        a,
    )
