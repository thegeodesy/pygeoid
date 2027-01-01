"""Pull back a supplied regional functional through a coefficient filter."""

from collections.abc import Mapping
from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in

from pygeoid.models._filter_operator import _filter_operator


class _FilterResponses(NamedTuple):
    source: str
    ordering: tuple
    transposed: u.Quantity
    mode_ids: tuple[str, ...]
    responses: u.Quantity


def _filter_responses(
    matrix,
    observable,
    modes,
    *,
    ordering,
    operator_ordering,
    observable_ordering,
    mode_ordering,
    active,
    source,
    prior_filter,
    unit,
):
    """Transpose a selected-site or basin linear functional.

    The filter matrix is dimensionless. Supply an explicitly ordered
    observable as physical-unit weights per dimensionless coefficient,
    and a mapping of signed source mode IDs to dimensionless vectors.
    Every ordering declares exactly the same coefficient layout, with
    explicit active support; inactive weights and responses must vanish.
    The output is the transposed weights and ordered signed responses,
    both in the requested physical unit. The caller supplies the
    regional functional, no filter provider or inverse is inferred.
    """
    if any(
        isinstance(keys, (str, bytes, set, frozenset, Mapping))
        for keys in (ordering, operator_ordering, observable_ordering, mode_ordering)
    ):
        raise ValueError("Expected ordered coefficient layouts")
    keys = tuple(ordering)
    if keys != tuple(observable_ordering) or keys != tuple(mode_ordering):
        raise ValueError("Incompatible observable or source mode ordering")
    if not isinstance(unit, u.Unit):
        raise TypeError("Expected explicit observable unit")
    w = magnitude_in(observable, unit)
    if (
        np.ma.is_masked(w)
        or np.asarray(w).dtype.kind not in "fiu"
        or np.shape(w) != (len(keys),)
        or not np.isfinite(w).all()
        or not isinstance(modes, Mapping)
        or not modes
        or any(not isinstance(key, str) or not key.strip() for key in modes)
    ):
        raise ValueError("Invalid functional or source mode declaration")
    vectors = []
    for mode in modes.values():
        values = magnitude_in(mode, u.dimensionless) if hasattr(mode, "units") else mode
        if (
            np.ma.is_masked(values)
            or np.asarray(values).dtype.kind not in "fiu"
            or np.shape(values) != (len(keys),)
            or not np.isfinite(values).all()
        ):
            raise ValueError("Invalid dimensionless source mode")
        vectors.append(values)
    response = np.column_stack(vectors)
    _, _, transpose, identity = _filter_operator(
        matrix,
        np.zeros(len(keys)),
        ordering=keys,
        operator_ordering=operator_ordering,
        active=active,
        source=source,
        prior_filter=prior_filter,
        responses=response,
    )
    if np.any(w[~np.asarray(active)]):
        raise ValueError("Observable has unavailable coefficient support")
    with np.errstate(over="raise", invalid="raise"):
        pulled = transpose(w)
        projected = pulled @ response
    if not np.isfinite(pulled).all() or not np.isfinite(projected).all():
        raise ValueError("Unrepresentable filter response")
    return _FilterResponses(
        identity, keys, pulled * unit, tuple(modes), projected * unit
    )
