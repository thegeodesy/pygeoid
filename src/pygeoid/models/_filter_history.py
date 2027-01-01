"""Validate declared monthly filter history and exact operator identity."""

from collections.abc import Mapping, Set
from typing import NamedTuple

import numpy as np
from thegeodesy.numerics import Harmonics, harmonic_index

from ._filter_operator import _harmonic_operator
from ._low_degree import _valid_month
from ._model import GravityModel


def _filter_history(
    model,
    matrix,
    *,
    centre,
    release,
    degree,
    product,
    identity,
    expected_identity,
    ordering,
    operator_ordering,
    modes,
    complete,
    prior,
):
    """Do not infer a DDK solution from supplied matrix values."""
    if any(
        isinstance(v, (Mapping, Set, str, bytes)) or np.ma.is_masked(v)
        for v in (ordering, operator_ordering)
    ):
        raise ValueError("Expected ordered coefficient identities")
    ordering = tuple(ordering)
    if (
        type(degree) is not int
        or centre not in ("CSR", "GFZ", "JPL")
        or release != "RL06"
        or degree not in (60, 96)
        or product not in ("raw", *(f"DDK{i}" for i in range(1, 9)))
        or not identity
        or identity != expected_identity
        or ordering != tuple(operator_ordering)
    ):
        raise ValueError("Invalid product or operator identity")
    if product != "raw" or prior:
        raise ValueError("Already filtered")
    if model.degree > degree:
        raise ValueError("Model exceeds declared product bandwidth")
    return _harmonic_operator(
        model,
        matrix,
        ordering=ordering,
        source=identity,
        prior_filter=None,
        modes=modes,
        complete=complete,
    )


class _FilteredMonth(NamedTuple):
    label: str | tuple[int, int]
    model: GravityModel | None
    metadata: dict | None


def _filter_sequence(
    rows,
    matrix,
    *,
    centre,
    release,
    degree,
    identity,
    expected_identity,
    operator_ordering,
    complete,
):
    """Apply one supplied operator to an explicitly matched release sequence.

    Supply a text label or a (year, month) pair for each month.
    Each input is (label, model, metadata), with metadata containing
    centre, release, degree, product, prior, ordering and modes. A gap
    has both model and metadata None. Named prefiltered products are
    preserved only if their explicit history matches the operator
    identity; a raw product with prior filtering is rejected. New
    operator applications record the exact identity in prior, without
    inferring any named DDK product from the matrix. The limit of
    1024 active coefficients applies only to dense operator applications.
    Prefiltered fields can retain the full declared degree band.
    """
    if (
        centre not in ("CSR", "GFZ", "JPL")
        or release != "RL06"
        or type(degree) is not int
        or degree not in (60, 96)
        or not isinstance(identity, str)
        or not identity.strip()
        or identity != expected_identity
        or complete is not True
        or isinstance(operator_ordering, (Mapping, Set, str, bytes))
        or np.ma.is_masked(operator_ordering)
    ):
        raise ValueError("Invalid sequence release or operator declaration")
    keys = tuple(operator_ordering)
    checked = []
    seen = set()
    first = None
    for label, model, metadata in rows:
        if (
            not (_valid_month(label) or isinstance(label, str) and label.strip())
            or label in seen
        ):
            raise ValueError("Invalid or repeated month identity")
        seen.add(label)
        if model is None:
            if metadata is not None:
                raise ValueError("Gap must have no field metadata")
            checked.append(_FilteredMonth(label, None, None))
            continue
        if (
            not isinstance(model, GravityModel)
            or not isinstance(metadata, Mapping)
            or set(metadata)
            != {"centre", "release", "degree", "product", "prior", "ordering", "modes"}
            or (metadata["centre"], metadata["release"], metadata["degree"])
            != (centre, release, degree)
            or type(metadata["degree"]) is not int
            or model.degree > degree
        ):
            raise ValueError("Mixed or incompatible monthly release support")
        if (
            model.frame is None
            or model.tide_system is None
            or (
                model.source and any("omitted" in n.lower() for n in model.source.notes)
            )
        ):
            raise ValueError("Expected known complete model support")
        if first is None:
            first = model
        if any(
            getattr(model, attr) != getattr(first, attr)
            for attr in (
                "body",
                "frame",
                "tide_system",
                "gm",
                "radius",
                "degree",
                "first_degree",
            )
        ):
            raise ValueError(
                "Inconsistent monthly physical convention or degree support"
            )
        ordering = metadata["ordering"]
        if (
            isinstance(ordering, (Mapping, Set, str, bytes))
            or np.ma.is_masked(ordering)
            or tuple(ordering) != keys
        ):
            raise ValueError("Incompatible monthly coefficient ordering")
        if (metadata["product"] == "raw" and len(keys) > 1024) or len(keys) != (
            model.degree + 1
        ) ** 2 - model.first_degree**2:
            raise ValueError("Invalid small operator degree support")
        expected = {
            (k, n, m)
            for n in range(model.first_degree, model.degree + 1)
            for m in range(n + 1)
            for k in (("C",) if m == 0 else ("C", "S"))
        }
        if len(set(keys)) != len(keys) or set(keys) != expected:
            raise ValueError("Incompatible harmonic ordering")
        modes = metadata["modes"]
        start = harmonic_index(model.first_degree, 0)
        if not isinstance(modes, Mapping) or any(
            not isinstance(key, str)
            or not key.strip()
            or not isinstance(mode, Harmonics)
            or mode.degree != model.degree
            or mode.cosine[:start].any()
            or mode.sine[:start].any()
            for key, mode in modes.items()
        ):
            raise ValueError("Incompatible labelled mode support")
        product, prior = metadata["product"], metadata["prior"]
        if not isinstance(prior, tuple) or any(
            not isinstance(item, str) or not item.strip() for item in prior
        ):
            raise ValueError("Expected explicit filter history tuple")
        if product == "raw":
            if prior:
                raise ValueError("Already filtered")
        elif product not in tuple(f"DDK{i}" for i in range(1, 9)) or prior != (
            identity,
        ):
            raise ValueError("Unmatched prefiltered product history")
        checked.append(
            _FilteredMonth(
                label, model, dict(metadata, ordering=keys, modes=dict(modes))
            )
        )
    result = []
    for label, model, metadata in checked:
        if model is None or metadata["product"] != "raw":
            result.append(_FilteredMonth(label, model, metadata))
            continue
        filtered, modes, applied = _filter_history(
            model,
            matrix,
            **metadata,
            identity=identity,
            expected_identity=expected_identity,
            operator_ordering=keys,
            complete=complete,
        )
        result.append(
            _FilteredMonth(
                label, filtered, dict(metadata, modes=modes, prior=(applied,))
            )
        )
    return tuple(result)
