"""Area projection of signed monthly equivalent-water responses."""

from typing import NamedTuple

import numpy as np
from scipy.sparse import csr_matrix
from thegeodesy import u
from thegeodesy.metrology import Quantity

from pygeoid.models._basin_support import _basin_support
from pygeoid.models._gravity import _ids
from pygeoid.models._low_degree import _valid_month
from pygeoid.models._model import _label


class _WaterBasin(NamedTuple):
    reference_identity: str
    cell_ids: tuple[str, ...]
    policy: str
    masks: dict
    monthly: dict
    diagnosis: dict
    months: tuple
    heights: Quantity | None

    def covariance(self, *, known_only=False):
        """Return joint available-month covariance in m², in months order."""
        if self.heights is None:
            return None
        return self.heights.covariance(self.heights, known_only=known_only)


def _water_basin(
    rows,
    areas,
    fractions,
    *,
    reference_identity,
    cell_ids,
    minimum_coverage,
    policy,
):
    """Average measured monthly water heights on explicit area support.

    Parameters
    ----------
    rows : iterable of tuple
        (month, reference identity, ordered cell IDs, height Quantity,
        missing mask). The measured vector contains only unmasked cells,
        in their declared order, as in the existing water responses.
        A gap has neither measurement nor mask. An observed, entirely
        masked month has no measurement and an all-True mask.
    areas : pint.Quantity
        Fixed cell areas in area units.
    fractions : array-like
        Fixed fractional basin membership per cell, between zero and one.
    reference_identity : str
        Common, already applied reference. No second subtraction.
    cell_ids : sequence of str
        Unique physical cells, in area and fraction order.
    minimum_coverage : float
        Minimum represented fraction of the original basin area.
    policy : {'monthly', 'intersection'}
        Use represented cells each month or common observed cells,
        respectively. Normalise the fixed area weights on that support.

    Returns
    -------
    _WaterBasin
        Original masks, monthly means, coverage, weights and diagnostics,
        and a joint metre measurement for the available months in order.
        Love-number, density and reference modes retain their original
        signed source identities and directions. A missing or inadequate
        month has no measurement in the joint result. Unknown shared
        contributions remain unknown unless covariance(known_only=True)
        is requested.

    Notes
    -----
    The supplied samples must already include the caller's matched load
    conventions and all applicable signed responses. Area projection does
    not infer uncertainties, change the reference or fill missing cells.
    No dense site covariance is constructed.

    Examples
    --------
    >>> q = Quantity.exact([1, 3]*u.mm)
    >>> b = _water_basin(
    ...     [("Jan", "ref", ("a", "b"), q, [False, False])],
    ...     [1, 3]*u.m**2, [1, 1], reference_identity="ref",
    ...     cell_ids=("a", "b"), minimum_coverage=1, policy="monthly")
    >>> round(float(b.heights.nominal.m_as(u.mm)[0]), 12)
    2.5
    """
    _label(reference_identity)
    cells = _ids(cell_ids)
    nominal_rows, measured, masks = [], {}, {}
    for month, reference, ids, heights, mask in rows:
        if not _valid_month(month):
            _label(month)
        if month in masks:
            raise ValueError("Duplicate month")
        if reference != reference_identity or _ids(ids) != cells:
            raise ValueError("Incompatible reference or ordered cell identities")
        if mask is None:
            if heights is not None:
                raise ValueError("Gap month cannot carry heights")
            nominal_rows.append((month, None, None))
            masks[month] = None
            continue
        missing = np.asarray(mask)
        if (
            np.ma.isMaskedArray(mask)
            or hasattr(mask, "units")
            or missing.dtype != bool
            or missing.shape != (len(cells),)
        ):
            raise ValueError("Invalid monthly water mask")
        missing = missing.copy()
        nominal = np.full(len(cells), np.nan)
        count = np.count_nonzero(~missing)
        if count:
            if not isinstance(heights, Quantity):
                raise TypeError("Expected measured active water heights")
            heights = heights.to(u.m)
            if heights.nominal.shape != (count,):
                raise ValueError("Water heights must match active cell support")
            nominal[~missing] = heights.nominal.magnitude
            measured[month] = heights
        elif heights is not None:
            raise ValueError("Entirely masked month cannot carry heights")
        nominal_rows.append((month, nominal * u.m, missing))
        masks[month] = tuple(map(bool, missing))

    monthly, diagnosis = _basin_support(
        nominal_rows,
        areas,
        fractions,
        cell_ids=cells,
        minimum_coverage=minimum_coverage,
        unit=u.m,
        policy=policy,
    )
    months, results = [], []
    for month, result in monthly.items():
        if result is None or result[0] is None:
            continue
        weights = csr_matrix(result[3][~np.asarray(masks[month])][None, :])
        responses = {
            source: weights @ matrix
            for source, matrix in measured[month].responses.items()
        }
        results.append(Quantity.from_responses(result[0], responses))
        months.append(month)
    return _WaterBasin(
        reference_identity,
        cells,
        policy,
        masks,
        monthly,
        diagnosis,
        tuple(months),
        Quantity.stack(results) if results else None,
    )
