"""Labelled slab-removal alternatives on one declared elevation support."""

from typing import NamedTuple

import numpy as np
from scipy.sparse import diags
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.gravity import slab_attraction
from thegeodesy.metrology import Quantity, propagate
from thegeodesy.referencing.heights import VerticalReference


def _density_pair(choices):
    if not isinstance(choices, (tuple, list)) or len(choices) != 2:
        raise ValueError("Declare land and submerged density contrasts")
    results = []
    for rho in choices:
        if isinstance(rho, u.Quantity):
            rho = Quantity.exact(rho)
        if not isinstance(rho, Quantity):
            raise TypeError("Expected a measured or explicitly unitful density")
        rho = rho.to(u.kg / u.m**3)
        if rho.nominal.ndim or rho.nominal.magnitude < 0:
            raise ValueError("Expected finite nonnegative scalar density contrasts")
        results.append(rho)
    return tuple(results)


def _removal(height, density, g, missing):
    """Signed nominal removal and first-order height and density responses."""
    unit = u.m / u.s**2
    density_unit = u.kg / u.m**3
    land, submerged = density
    h = height.nominal.magnitude
    x, y = land.nominal.magnitude, submerged.nominal.magnitude
    rho = np.where(h < 0, y, x) * density_unit
    boundary = (h == 0) & ~missing
    if (
        x != y
        and boundary.any()
        and any(
            response[boundary].count_nonzero() for response in height.responses.values()
        )
    ):
        raise ValueError("Undefined two-sided uncertainty response at zero height")
    safe = np.where(missing, 0.0, h) * u.m

    def attraction(h, rho):
        return -slab_attraction(h, density_contrast=rho, gravitational_constant=g)

    nominal = attraction(safe, rho)
    # Jacobian in SI output magnitudes per SI input magnitude. Zero rows
    # retain missingness and suppress all correction responses there.
    dh = attraction(np.where(missing, 0.0, 1.0) * u.m, rho).m_as(unit)
    drho = attraction(safe, 1 * density_unit).m_as(unit)
    return propagate(
        nominal,
        (height, diags(dh)),
        (land, np.where(h < 0, 0.0, drho)[:, None]),
        (submerged, np.where(h < 0, drho, 0.0)[:, None]),
    )


class _SlabSamples(NamedTuple):
    original: ObservationVector
    elevation: ObservationVector
    reference: VerticalReference
    first_density: tuple[Quantity, Quantity]
    second_density: tuple[Quantity, Quantity]
    first_term: ObservationVector
    second_term: ObservationVector
    first: ObservationVector
    second: ObservationVector
    difference: ObservationVector


def _slab_samples(
    field,
    elevation,
    *,
    reference,
    first_density,
    second_density,
    gravitational_constant,
):
    """Compare signed slab removals on identical labelled elevation support.

    Parameters
    ----------
    field : ObservationVector
        Original uncorrected downward-positive scalar acceleration field.
    elevation : ObservationVector
        Signed upward elevation relative to the declared opposite slab face.
        Evaluation identities and order must exactly match field.
    reference : VerticalReference
        Caller-declared elevation datum; no datum, height or tide conversion.
    first_density, second_density : pair of quantities
        Land (nonnegative elevation) and submerged (negative elevation)
        nonnegative scalar density contrasts in kg/m³ or equivalent.
        Supply a measured Quantity for signed source responses, or a
        unitful pint quantity to declare an exact contrast.
    gravitational_constant : pint.Quantity
        Explicit positive scalar G, in m³/(kg s²) or equivalent, held fixed.

    Returns
    -------
    _SlabSamples
        Original uncorrected field and elevation, reference and declared
        densities, both signed removal terms and both corrected fields,
        and second minus first in m/s². All derived observations share
        the union of input masks; masked correction/difference rows carry
        zero placeholders, not valid zeros.

    Notes
    -----
    A removal is -2*pi*G*rho*h. Negative elevation reverses its sign;
    submerged contrast is supplied explicitly, not inferred from density
    or elevation by a material classification. Use the released slab
    attraction and its signed linearisation. Common density, field and
    elevation uncertainty sources retain their identities. Evaluate the
    difference directly with second-minus-first density contrasts, not by
    subtracting rounded corrected fields: the common field cancels both
    nominally and in its response, while shared height/density paths remain.
    At exact zero elevation the nominal term vanishes; reject uncertain
    active zero heights if the land and submerged nominal slopes differ.
    This is an infinite slab, not a full terrain or Bouguer anomaly model.

    Examples
    --------
    >>> f = ObservationVector(["above", "below"], Quantity.exact([0, 0]*u.mGal))
    >>> h = ObservationVector(["above", "below"], Quantity.exact([100, -100]*u.m))
    >>> r = _slab_samples(f, h, reference=VerticalReference("local", "face", None),
    ...     first_density=(2670*u.kg/u.m**3, 1645*u.kg/u.m**3),
    ...     second_density=(2500*u.kg/u.m**3, 1475*u.kg/u.m**3),
    ...     gravitational_constant=6.6743e-11*u.m**3/u.kg/u.s**2)
    >>> np.round(r.difference.values.nominal.m_as(u.mGal), 6).tolist()
    [0.71291, -0.71291]
    """
    if (
        not isinstance(field, ObservationVector)
        or not isinstance(elevation, ObservationVector)
        or field.ids != elevation.ids
        or not isinstance(reference, VerticalReference)
        or not isinstance(gravitational_constant, u.Quantity)
    ):
        raise ValueError("Require aligned field/elevation and explicit reference/G")
    original = field.values.to(u.m / u.s**2)
    height = elevation.values.to(u.m)
    missing = np.asarray(field.mask) | np.asarray(elevation.mask)
    first = _density_pair(first_density)
    second = _density_pair(second_density)
    a = _removal(height, first, gravitational_constant, missing)
    b = _removal(height, second, gravitational_constant, missing)
    delta = tuple(y - x for x, y in zip(first, second, strict=True))
    contrast = _removal(height, delta, gravitational_constant, missing)

    def rows(values):
        return ObservationVector(field.ids, values, missing)

    return _SlabSamples(
        field,
        elevation,
        reference,
        first,
        second,
        rows(a),
        rows(b),
        rows(original + a),
        rows(original + b),
        rows(contrast),
    )
