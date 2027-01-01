"""Bounded text exchange of explicitly ordered labelled result rows."""

import csv
import re
from collections.abc import Mapping
from decimal import Decimal

import numpy as np
from thegeodesy import u


def _exchange_declaration(coordinates, quantities, missing, expected_rows):
    if (
        not isinstance(coordinates, Mapping)
        or not isinstance(quantities, Mapping)
        or any(
            not isinstance(name, str)
            or not name.strip()
            or not isinstance(unit, u.Unit)
            for name, unit in (*coordinates.items(), *quantities.items())
        )
        or {"ids", "missing"} & set(coordinates)
        or type(expected_rows) is not int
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


def _field_exchange(stream, blocks, *, coordinates, quantities, missing, expected_rows):
    """Blocks contain (node mapping, ordered scalar results) rows.

    Coordinate columns are taken from each node's mapping. Values and
    coordinates are converted to caller-declared units before writing.
    """
    _exchange_declaration(coordinates, quantities, missing, expected_rows)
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
            if not key.strip() or "\r" in key:
                raise ValueError("Invalid exchange ID")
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


_DECIMAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


def _read_field_exchange(
    stream, *, coordinates, quantities, missing, expected_rows, line_limit=65536
):
    """Read the writer's CSV rows with an explicit ordered schema.

    Return (node mapping, tuple of scalar quantities or None) pairs, in
    file order. IDs are literal strings, with no numeric coercion. True
    missing fields retain None. Since the writer does not distinguish
    a row mask from all of its result columns being absent, both decode
    as a missing row (when at least one result column is declared).
    The character bound includes the full logical CSV record, including quoted
    newlines. The expected row count bounds the retained table.
    """
    if type(line_limit) is not int or line_limit <= 0:
        raise ValueError("Invalid exchange schema or record budget")
    _exchange_declaration(coordinates, quantities, missing, expected_rows)

    remaining = line_limit

    def lines():
        nonlocal remaining
        while True:
            line = stream.readline(remaining + 1)
            if not line:
                return
            if len(line) > remaining:
                raise ValueError("Exchange record budget exceeded")
            remaining -= len(line)
            yield line

    reader = csv.reader(lines(), strict=True)

    def read_record():
        nonlocal remaining
        remaining = line_limit
        try:
            return next(reader, None)
        except csv.Error as exc:
            raise ValueError(f"Invalid CSV at line {reader.line_num}") from exc

    header = [
        "id",
        *(f"{k} [{unit}]" for k, unit in (*coordinates.items(), *quantities.items())),
    ]
    if read_record() != header:
        raise ValueError(
            "Exchange header does not match declared field order and units"
        )

    def decode(token, unit):
        if token == missing:
            return None
        if not _DECIMAL.fullmatch(token):
            raise ValueError("Invalid decimal exchange value")
        value = float(token)
        if not np.isfinite(value) or (value == 0 and Decimal(token) != 0):
            raise ValueError("Exchange value outside binary64 range")
        return value * unit

    rows = []
    seen = set()
    while (row := read_record()) is not None:
        if len(row) != len(header) or len(rows) >= expected_rows:
            raise ValueError("Wrong field count or expected row count")
        key = row[0]
        if not key.strip() or "\r" in key:
            raise ValueError("Invalid exchange ID")
        if key in seen:
            raise ValueError("Duplicate ID")
        seen.add(key)
        try:
            node = {"ids": key}
            node.update(
                (name, decode(token, unit))
                for (name, unit), token in zip(
                    coordinates.items(), row[1 : 1 + len(coordinates)], strict=True
                )
            )
            values = tuple(
                decode(token, unit)
                for unit, token in zip(
                    quantities.values(), row[1 + len(coordinates) :], strict=True
                )
            )
        except (ValueError, ArithmeticError) as exc:
            raise ValueError(
                f"Invalid exchange value at line {reader.line_num}: {exc}"
            ) from exc
        node["missing"] = bool(values) and all(v is None for v in values)
        rows.append((node, values))
    if len(rows) != expected_rows:
        raise ValueError("Incorrect row count")
    return tuple(rows)
