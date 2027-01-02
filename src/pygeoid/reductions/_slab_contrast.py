"""Signed slab contrasts on two independently declared elevation supports."""

from typing import NamedTuple

import numpy as np
from scipy.sparse import diags
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.metrology import Quantity, propagate
from thegeodesy.referencing.heights import VerticalReference

from ._slab_samples import _density_pair, _removal


class _SlabContrast(NamedTuple):
    original: ObservationVector
    first_elevation: ObservationVector
    second_elevation: ObservationVector
    first_reference: VerticalReference
    second_reference: VerticalReference
    first_density: tuple[Quantity, Quantity]
    second_density: tuple[Quantity, Quantity]
    first_term: ObservationVector
    second_term: ObservationVector
    first: ObservationVector
    second: ObservationVector
    difference: ObservationVector


def _slab_contrast(
    field,
    first_elevation,
    second_elevation,
    *,
    first_reference,
    second_reference,
    first_density,
    second_density,
    gravitational_constant,
):
    """Compare signed slab removals using two explicitly supplied heights.

    Parameters
    ----------
    field : ObservationVector
        Common uncorrected downward-positive scalar acceleration.
    first_elevation, second_elevation : ObservationVector
        Two signed upward elevations in length units relative to their
        respective declared opposite slab faces. Each must have exactly
        the same ordered observation identities as the field.
    first_reference, second_reference : VerticalReference
        Explicit elevation conventions; no conversion between them
        or physical equivalence is inferred.
    first_density, second_density : pair of quantities
        Land and submerged nonnegative scalar density contrasts for
        each height choice, in kg/m³ or equivalent. A measured Quantity
        carries signed responses; a unitful pint quantity is exact.
    gravitational_constant : pint.Quantity
        Positive scalar G held fixed, in m³/(kg s²) or equivalent.

    Returns
    -------
    _SlabContrast
        Original input evidence, both signed slab removals and corrected
        accelerations, and second minus first in m/s². Each correction
        uses the union of its own elevation and field masks. The
        difference requires both available and has zero placeholders
        and zero responses at masked rows.

    Notes
    -----
    Removal is -2*pi*G*rho*h. Each elevation determines its own land or
    submerged branch, including a possible sign change between choices.
    The contrast subtracts the signed slab terms, not the rounded
    corrected fields; the common uncorrected field cancels. The existing
    slab response helper retains shared height and density source
    identities and refuses uncertain active zero heights with different
    nominal branch slopes. The two slab faces are caller declarations,
    not a height-datum conversion or a full terrain reduction.

    Examples
    --------
    >>> f = ObservationVector(["a"], Quantity.exact([0]*u.mGal))
    >>> h1 = ObservationVector(["a"], Quantity.exact([100]*u.m))
    >>> h2 = ObservationVector(["a"], Quantity.exact([-100]*u.m))
    >>> r = _slab_contrast(
    ...     f, h1, h2, first_reference=VerticalReference("local", "A", None),
    ...     second_reference=VerticalReference("local", "B", None),
    ...     first_density=(2670*u.kg/u.m**3, 1645*u.kg/u.m**3),
    ...     second_density=(2670*u.kg/u.m**3, 1645*u.kg/u.m**3),
    ...     gravitational_constant=6.6743e-11*u.m**3/u.kg/u.s**2)
    >>> bool(r.first_term.values.nominal.m_as(u.mGal)[0] < 0)
    True
    >>> bool(r.second_term.values.nominal.m_as(u.mGal)[0] > 0)
    True
    """
    if (
        not all(
            isinstance(item, ObservationVector)
            for item in (field, first_elevation, second_elevation)
        )
        or field.ids != first_elevation.ids
        or field.ids != second_elevation.ids
        or not isinstance(first_reference, VerticalReference)
        or not isinstance(second_reference, VerticalReference)
        or not isinstance(gravitational_constant, u.Quantity)
    ):
        raise ValueError("Require aligned field/elevations and explicit references/G")
    unit = u.m / u.s**2
    original = field.values.to(unit)
    first = _density_pair(first_density)
    second = _density_pair(second_density)
    missing_a = np.asarray(field.mask) | np.asarray(first_elevation.mask)
    missing_b = np.asarray(field.mask) | np.asarray(second_elevation.mask)
    a = _removal(
        first_elevation.values.to(u.m), first, gravitational_constant, missing_a
    )
    b = _removal(
        second_elevation.values.to(u.m), second, gravitational_constant, missing_b
    )
    missing = missing_a | missing_b
    contrast = b - a
    # Mask the contrast's payload and all its signed source responses,
    # while retaining each original correction's independent availability.
    contrast = propagate(
        np.where(missing, 0.0, contrast.nominal.m_as(unit)) * unit,
        (contrast, diags((~missing).astype(float))),
    )
    return _SlabContrast(
        field,
        first_elevation,
        second_elevation,
        first_reference,
        second_reference,
        first,
        second,
        ObservationVector(field.ids, a, missing_a),
        ObservationVector(field.ids, b, missing_b),
        ObservationVector(field.ids, original + a, missing_a),
        ObservationVector(field.ids, original + b, missing_b),
        ObservationVector(field.ids, contrast, missing),
    )
