"""Bounded text exchange of explicitly ordered labelled result rows."""

import csv

import numpy as np


def _field_exchange(stream, blocks, *, coordinates, quantities, missing, expected_rows):
    """Blocks contain (node mapping, ordered scalar results) rows.

    Coordinate columns are taken from each node's mapping. Values and
    coordinates are converted to caller-declared units before writing.
    """
    if (
        type(expected_rows) is not int
        or expected_rows < 0
        or not isinstance(missing, str)
        or not missing
        or "\n" in missing
        or "\r" in missing
        or set(coordinates) & set(quantities)
        or "id" in coordinates
        or "id" in quantities
    ):
        raise ValueError("Invalid exchange declaration")
    try:
        code = float(missing)
    except ValueError:
        pass
    else:
        if np.isfinite(code):
            raise ValueError("Missing marker could denote a valid value")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(
        [
            "id",
            *(
                f"{k} [{unit}]"
                for k, unit in (*coordinates.items(), *quantities.items())
            ),
        ]
    )
    count = 0
    seen = set()
    for block in blocks:
        for node, values in block:
            if not isinstance(node["missing"], (bool, np.bool_)):
                raise ValueError("Invalid missing flag")
            key = str(node["ids"])
            if key in seen or count >= expected_rows or len(values) != len(quantities):
                raise ValueError("Duplicate ID or wrong expected row count")
            seen.add(key)
            count += 1

            def render(v, unit):
                if v is None:
                    return missing
                x = v.m_as(unit)
                if (
                    np.ma.is_masked(x)
                    or np.ndim(x)
                    or np.asarray(x).dtype.kind not in "fiu"
                    or not np.isfinite(x)
                ):
                    raise ValueError("Invalid scalar result")
                return repr(float(x))

            writer.writerow(
                [
                    key,
                    *(render(node[k], unit) for k, unit in coordinates.items()),
                    *(
                        render(None if node["missing"] else v, unit)
                        for v, unit in zip(values, quantities.values(), strict=True)
                    ),
                ]
            )
    if count != expected_rows:
        raise ValueError("Incorrect row count")
    return count
