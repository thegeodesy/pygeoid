"""Bounded assembly of caller-labelled grid results."""

from thegeodesy.data import ObservationVector
from thegeodesy.metrology import magnitude_in


def _grid_results(blocks, columns, *, quantities):
    """Yield original node rows and explicit ordered result quantities.

    Each column group contains exactly the IDs of its corresponding block.
    """
    order = tuple(quantities)
    if len(set(order)) != len(order):
        raise ValueError("Duplicate quantity")
    next_id = 0
    for block, group in zip(blocks, columns, strict=True):
        if tuple(group) != order:
            raise ValueError("Incompatible quantity ordering")
        ids = tuple(map(str, block["ids"]))
        if ids != tuple(map(str, range(next_id, next_id + len(ids)))):
            raise ValueError("Expected consecutive grid evaluation IDs")
        next_id += len(ids)
        result = []
        for key, unit in quantities.items():
            v = group[key]
            if not isinstance(v, ObservationVector) or set(v.ids) != set(ids):
                raise ValueError("Invalid result IDs")
            v = v.take(ids)
            data = magnitude_in(v.values.nominal, unit) * unit
            result.append(
                [
                    None if masked or absent else x
                    for x, masked, absent in zip(
                        data, v.mask, block["missing"], strict=True
                    )
                ]
            )
        for i in range(len(ids)):
            yield (
                {name: value[i] for name, value in block.items()},
                tuple(v[i] for v in result),
            )
