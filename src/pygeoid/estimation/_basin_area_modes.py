"""Signed fractional-area modes of a normalised basin mean."""

from collections.abc import Mapping
from math import fsum

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in

from pygeoid.models._basin_support import _basin_support
from pygeoid.models._model import _label

from ._basin_responses import _BasinResponse


def _basin_area_modes(
    rows,
    areas,
    fractions,
    *,
    cell_ids,
    minimum_coverage,
    unit,
    policy,
    modes,
):
    """Differentiate a water mean with respect to fractional membership.

    Parameters
    ----------
    rows : iterable of tuple
        Month, cell-aligned water heights and Boolean missing mask. A
        gap has neither heights nor mask.
    areas : pint.Quantity
        Fixed physical cell areas.
    fractions : array-like
        Nominal dimensionless fractions, between zero and one.
    cell_ids : sequence
        Ordered, unique physical cell identities.
    minimum_coverage : float
        Minimum fraction of the original basin area represented.
    unit : pint.Unit
        Height and signed response unit, compatible with metres.
    policy : {'monthly', 'intersection'}
        Use individual monthly or common observed support.
    modes : mapping of str to array-like
        Signed dimensionless fractional-area directions, one per shared
        independent source, in cell order. Each already includes the
        source's standard uncertainty. At a fraction of zero or one the
        direction must vanish for a two-sided physical perturbation.

    Returns
    -------
    _BasinResponse
        Nominal means and diagnostics, available months, source labels,
        signed responses in the requested unit and their joint covariance.

    Notes
    -----
    On fixed represented support S, the response to a direction df is
    sum_S A df (h - mean) / sum_S A f. Coverage and membership selection
    are evaluated at the nominal fractions; the derivative is conditional
    on that selection, including at the coverage threshold. No uncertainty
    of eligibility, heights or cell areas is inferred.

    Examples
    --------
    >>> b = _basin_area_modes(
    ...     [("Jan", [1, 3]*u.mm, [False, False])],
    ...     [1, 1]*u.m**2, [0.5, 0.5], cell_ids=("a", "b"),
    ...     minimum_coverage=1, unit=u.mm, policy="monthly",
    ...     modes={"boundary": [-0.1, 0.1]})
    >>> round(float(b.responses.m_as(u.mm)[0, 0]), 12)
    0.2
    """
    unit = u.Unit(unit)
    (1 * unit).to(u.m)
    rows = tuple(rows)
    monthly, diagnosis = _basin_support(
        rows,
        areas,
        fractions,
        cell_ids=cell_ids,
        minimum_coverage=minimum_coverage,
        unit=unit,
        policy=policy,
    )
    a = np.asarray(magnitude_in(areas, u.m**2), dtype=float)
    f = np.asarray(fractions, dtype=float)
    if not isinstance(modes, Mapping):
        raise ValueError("Invalid fractional-area source labels")
    directions = []
    for name, raw in modes.items():
        _label(name)
        d = np.asarray(raw)
        if (
            hasattr(raw, "units")
            or np.ma.is_masked(raw)
            or d.dtype.kind not in "fiu"
            or d.shape != f.shape
            or not np.isfinite(d).all()
            or np.any((d != 0) & ((f == 0) | (f == 1)))
        ):
            raise ValueError("Invalid or non-tangent fractional-area direction")
        directions.append(d.astype(float))

    months, responses = [], []
    for month, values, _ in rows:
        result = monthly[month]
        if result is None or result[0] is None:
            continue
        _, _, effective, weights = result
        active = weights > 0
        h = np.asarray(magnitude_in(values, unit), dtype=float)[active]
        # Centre before averaging to preserve exactly constant fields.
        delta = h - h[0]
        centred = delta - fsum(weights[active] * delta)
        area = effective.m_as(u.m**2)
        with np.errstate(over="ignore", invalid="ignore"):
            projected = [
                fsum((a[active] / area) * d[active] * centred) for d in directions
            ]
        months.append(month)
        responses.append(projected)
    matrix = np.asarray(responses, dtype=float).reshape(len(months), len(directions))
    with np.errstate(over="ignore", invalid="ignore"):
        covariance = matrix @ matrix.T
    if (
        not np.isfinite(matrix).all()
        or not np.isfinite(covariance).all()
        or np.any((np.diag(covariance) == 0) & np.any(matrix != 0, axis=1))
    ):
        raise ValueError("Unrepresentable fractional-area response")
    return _BasinResponse(
        monthly,
        diagnosis,
        tuple(months),
        tuple(modes),
        matrix * unit,
        covariance * unit**2,
    )
