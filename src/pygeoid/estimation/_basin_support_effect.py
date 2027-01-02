"""Separate observed field change from changes in represented basin area."""

from collections.abc import Mapping, Set
from math import fsum
from typing import NamedTuple

import numpy as np
from thegeodesy import u

from pygeoid.models._basin_support import _basin_support


class _BasinSupportEffect(NamedTuple):
    months: tuple
    native: dict
    common: dict
    native_diagnosis: dict
    common_diagnosis: dict
    native_change: u.Quantity | None
    common_change: u.Quantity | None
    coverage_effect: u.Quantity | None


def _difference(left, right, left_weights, right_weights):
    """Project a signed difference after removing an arbitrary common level."""
    a, b = left_weights > 0, right_weights > 0
    x, y = left[a], right[b]
    anchor = np.clip(0.0, min(x.min(), y.min()), max(x.max(), y.max()))
    return fsum(
        (*(-left_weights[a] * (x - anchor)), *(right_weights[b] * (y - anchor)))
    )


def _support_change(values, native, common):
    active = (native > 0) | (common > 0)
    x = values[active]
    anchor = np.clip(0.0, x.min(), x.max())
    return fsum((native[active] - common[active]) * (x - anchor))


def _basin_support_effect(rows, areas, fractions, *, cell_ids, minimum_coverage, unit):
    """Contrast two basin fields on native and common valid cells.

    Parameters
    ----------
    rows : iterable
        Exactly two (month ID, cell quantity or None, Boolean missing
        mask or None) rows, in the desired chronological or contrast
        order. Missing months have no mask, as for existing basin support.
    areas : pint.Quantity
        Cell areas, convertible to square metres.
    fractions : array_like
        Fixed fraction of each physical cell in the basin, within [0,1].
    cell_ids : sequence
        Unique ordered physical cell identities shared by both maps.
    minimum_coverage : float
        Required represented fraction of the original basin, independently
        applied to native and common support.
    unit : pint.Unit or str
        Explicit compatible output unit.

    Returns
    -------
    _BasinSupportEffect
        Both native and common means, area/coverage/weight diagnostics,
        signed second-minus-first native and common changes, and coverage
        contribution (native change minus common change). Unavailable
        changes and coverage contribution are None, not physical zeros.

    Notes
    -----
    Use one fixed basin geometry. Common support includes only cells
    valid at both times, never cells from an absent month. Coverage
    contribution is the difference between native and common projections,
    computed after removing a level within each map; this preserves
    small contrasts on a large common background. The decomposition is
    algebraic, not an estimate of the field in unobserved cells. The
    caller establishes compatible quantities, frames, epoch labels and
    physical geometry. No interpolation, covariance or population claim.

    Examples
    --------
    >>> rows = [("a", [0,2,4]*u.mm, [False,False,True]),
    ...         ("b", [0,2,4]*u.mm, [True,False,False])]
    >>> r = _basin_support_effect(rows, [1,1,1]*u.m**2, [1,1,1],
    ...     cell_ids=("x","y","z"), minimum_coverage=0, unit=u.mm)
    >>> [float(v.magnitude) for v in
    ...  (r.native_change,r.common_change,r.coverage_effect)]
    [2.0, 0.0, 2.0]
    """
    rows = tuple(rows)
    if len(rows) != 2:
        raise ValueError("Expected exactly two basin map rows")
    if isinstance(cell_ids, (str, bytes, Mapping, Set)) or np.ma.is_masked(cell_ids):
        raise ValueError("Expected ordered physical cell identities")
    ids = tuple(cell_ids)
    unit = u.Unit(unit)
    kw = dict(cell_ids=ids, minimum_coverage=minimum_coverage, unit=unit)
    native, nd = _basin_support(rows, areas, fractions, policy="monthly", **kw)
    # Intersection of one observed month and a gap is empty, not simply
    # the support of the remaining month as in a multi-month reference.
    both = all(v is not None for _, v, _ in rows)
    common_rows = (
        rows
        if both
        else tuple(
            (k, v, None if v is None else np.ones(len(ids), dtype=bool))
            for k, v, _ in rows
        )
    )
    common, cd = _basin_support(
        common_rows, areas, fractions, policy="intersection", **kw
    )
    months = tuple(k for k, _, _ in rows)

    def weights(results):
        for value in results.values():
            if (
                value is not None
                and value[0] is not None
                and not np.isfinite(value[0].m_as(unit))
            ):
                raise ValueError("Unrepresentable basin mean")
        if any(results[k] is None or results[k][0] is None for k in months):
            return None
        return tuple(results[k][3] for k in months)

    nw, cw = weights(native), weights(common)
    nc, cc, effect = None, None, None
    if both:
        x, y = (np.asarray(v.m_as(unit), dtype=float) for _, v, _ in rows)
        try:
            with np.errstate(over="ignore", invalid="ignore"):
                if nw is not None:
                    nc = _difference(x, y, *nw)
                if cw is not None:
                    cc = _difference(x, y, *cw)
                if nw is not None and cw is not None:
                    effect = fsum(
                        (
                            _support_change(y, nw[1], cw[1]),
                            -_support_change(x, nw[0], cw[0]),
                        )
                    )
        except (ValueError, OverflowError) as exc:
            raise ValueError("Unrepresentable basin support contribution") from exc
    changes = nc, cc, effect
    if any(v is not None and not np.isfinite(v) for v in changes):
        raise ValueError("Unrepresentable basin support contribution")
    return _BasinSupportEffect(
        months,
        native,
        common,
        nd,
        cd,
        *(None if v is None else v * unit for v in changes),
    )
