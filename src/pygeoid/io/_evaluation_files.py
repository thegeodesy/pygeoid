"""Explicit calculator-result files, distinct from coefficient documents."""

import os
from dataclasses import dataclass
from decimal import Decimal
from io import StringIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import MappingProxyType

import numpy as np
from thegeodesy import u

from ._field_exchange import (
    _DECIMAL,
    _exchange_declaration,
    _field_exchange,
    _read_field_exchange,
)
from ._gdf_header import GDFHeader, read_gdf_header
from ._gdf_rows import _geometry
from ._grid_axes import _degrees
from ._grid_results import _grid_results
from ._point_layout import PointTable


def _decimal(token):
    if not _DECIMAL.fullmatch(token):
        raise ValueError("Invalid decimal GDF value")
    value = float(token)
    if not np.isfinite(value) or (value == 0 and Decimal(token) != 0):
        raise ValueError("GDF value outside binary64 range")
    return value


def _scalar(value, unit):
    raw = value.m_as(unit)
    if (
        np.ndim(raw)
        or np.ma.is_masked(raw)
        or np.asarray(raw).dtype.kind not in "fiu"
        or not np.isfinite(float(raw))
    ):
        raise ValueError("Invalid nominal scalar")
    return float(raw)


def _lines(stream, limit):
    while line := stream.readline(limit + 1):
        if len(line) > limit:
            raise ValueError("GDF line budget exceeded")
        yield line


def _gdf_schema(header, coordinates, quantities, expected_rows, tolerance):
    if (
        tuple(coordinates.items()) != (("longitude", u.deg), ("latitude", u.deg))
        or tuple(quantities) != (header.functional,)
        or not isinstance(quantities[header.functional], u.Unit)
        or expected_rows != header.shape[0] * header.shape[1]
        or type(tolerance) not in (int, float)
        or not 0 <= tolerance < header.step / 2
    ):
        raise ValueError("GDF layout, count or coordinate tolerance differs")
    # The literal declaration is preserved; never infer units from functional.
    try:
        declared = u.Unit(header.unit)
    except (ValueError, AttributeError, LookupError) as exc:
        raise ValueError("Unsupported GDF unit declaration") from exc
    if quantities[header.functional] != declared:
        raise ValueError("GDF unit differs from explicit result unit")
    gap = dict(header.declarations).get("gapvalue")
    if gap is not None:
        _decimal(gap)
    return gap


def _gdf_index(shape, geometry, lon, lat):
    """Match a decimal node before rounding to the result representation."""
    west, east, south, north, step, tolerance = geometry
    x, y = _degrees(lon), _degrees(lat)
    if not -90 <= y <= 90 or not -180 <= x <= 360:
        raise ValueError("GDF coordinate outside geographic support")
    offsets = ((y, south, north), (x, west, east))
    indices = []
    for (value, start, end), n in zip(offsets, shape, strict=True):
        index = round((value - start) / step)
        if (
            not 0 <= index < n
            or abs(value - (start + index * step)) > tolerance
            or index == n - 1
            and abs(value - end) > tolerance
        ):
            raise ValueError("GDF coordinate outside sample support")
        indices.append(index)
    return tuple(indices)


def _read_gdf(stream, coordinates, quantities, expected_rows, line_limit, tolerance):
    lines = _lines(stream, line_limit)
    header = read_gdf_header(lines)
    gap = _gdf_schema(header, coordinates, quantities, expected_rows, tolerance)
    unit = quantities[header.functional]
    geometry = _geometry(header, tolerance)
    rows, seen = [], set()
    for line in lines:
        fields = line.split()
        if len(fields) != 3 or len(rows) >= expected_rows:
            raise ValueError("Incorrect GDF field or row count")
        lon, lat, value = map(_decimal, fields)
        index = _gdf_index(header.shape, geometry, fields[0], fields[1])
        if index != _gdf_index(header.shape, geometry, lon, lat):
            raise ValueError("GDF node identity lost in binary64")
        if index in seen:
            raise ValueError("Duplicate GDF sample")
        seen.add(index)
        missing = gap is not None and Decimal(fields[2]) == Decimal(gap)
        if not missing and gap is not None and value == float(gap):
            raise ValueError("GDF value indistinguishable from gap in binary64")
        rows.append(
            (
                dict(
                    ids=str(len(rows)),
                    longitude=lon * u.deg,
                    latitude=lat * u.deg,
                    missing=missing,
                ),
                (None if missing else value * unit,),
            )
        )
    if len(rows) != expected_rows:
        raise ValueError("Incorrect GDF row count")
    return header, rows


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """Labelled scalar results in explicit source field and row order.

    Parameters
    ----------
    coordinates, quantities : mapping of str to pint.Unit
        Ordered coordinate and functional columns.
    rows : iterable of tuple
        Node mappings and tuples of scalar quantities or None, in source
        order. IDs are literal strings, not station names or coordinates.
    missing : str or None
        CSV missing marker, or None for GDF (whose gap is declared in its
        header). CSV does not distinguish an all-masked row from individually
        masked results.
    header : GDFHeader or None
        Original GDF header, including literal provenance declarations;
        None for the labelled field exchange CSV.
    point_metadata : tuple
        Optional original point rows, evaluation IDs and mask reasons from
        PointTable.write_results. These cannot be represented in the CSV
        and are not silently discarded on export.
    coordinate_tolerance : float or None
        Explicit absolute degree tolerance for matching GDF sample positions,
        strictly below half the declared step. Decimal coordinates must
        match both before and after binary64 conversion. No registration
        is inferred.

    Notes
    -----
    No calculator service is contacted. No functional, units, support order
    or missing sentinel is inferred from a filename. GDF support is limited
    to the inspected long_lat_value rectangular header profile. CSV stores
    binary64 nominal scalars, not uncertainty, and GDF uses literal source
    row order (IDs are zero-based row indices). Coordinates are converted
    only to the explicit declared units. Grid exchange retains the selected
    coordinates and flat IDs, not registration or physical seam identity.
    Neither format preserves decimal spelling of the numeric data rows.

    Examples
    --------
    >>> from pygeoid.io import EvaluationResult
    >>> from thegeodesy import u
    >>> result = EvaluationResult(
    ...     {"latitude": u.deg}, {"geoid": u.m},
    ...     (({"ids": "001", "latitude": 1*u.deg, "missing": False},
    ...       (2*u.m,)),), "NA")
    >>> result.rows[0][0]["ids"]
    '001'
    >>> float(result.rows[0][1][0].m_as(u.cm))
    200.0
    """

    coordinates: dict
    quantities: dict
    rows: tuple
    missing: str | None
    header: GDFHeader | None = None
    point_metadata: tuple = ()
    coordinate_tolerance: float | None = None

    def __post_init__(self):
        coordinates, quantities = dict(self.coordinates), dict(self.quantities)
        source = tuple(self.rows)
        if not quantities:
            raise ValueError("Expected functional columns")
        if self.header is None:
            if self.coordinate_tolerance is not None:
                raise ValueError("Coordinate tolerance belongs to GDF")
            _exchange_declaration(coordinates, quantities, self.missing, len(source))
        elif not isinstance(self.header, GDFHeader) or self.missing is not None:
            raise ValueError("Expected GDF header and its declared gap")
        else:
            _gdf_schema(
                self.header,
                coordinates,
                quantities,
                len(source),
                self.coordinate_tolerance,
            )

        rows, seen = [], set()
        for node, values in source:
            values = tuple(values)
            if (
                set(node) != {"ids", "missing", *coordinates}
                or not isinstance(node["ids"], str)
                or not node["ids"].strip()
                or "\r" in node["ids"]
                or node["ids"] in seen
                or type(node["missing"]) not in (bool, np.bool_)
                or len(values) != len(quantities)
                or node["missing"]
                and any(v is not None for v in values)
            ):
                raise ValueError("Invalid result node, ID or mask")
            seen.add(node["ids"])
            node = dict(node)
            node["missing"] = all(v is None for v in values)
            for name, unit in coordinates.items():
                if node[name] is not None:
                    node[name] = _scalar(node[name], unit) * unit
                elif self.header is not None:
                    raise ValueError("Missing GDF coordinate")
            values = tuple(
                None if v is None else _scalar(v, unit) * unit
                for v, unit in zip(values, quantities.values(), strict=True)
            )
            rows.append((MappingProxyType(node), values))
        object.__setattr__(self, "coordinates", MappingProxyType(coordinates))
        object.__setattr__(self, "quantities", MappingProxyType(quantities))
        object.__setattr__(self, "rows", tuple(rows))
        object.__setattr__(
            self,
            "point_metadata",
            tuple(
                (row, key, MappingProxyType(dict(reasons)))
                for row, key, reasons in self.point_metadata
            ),
        )
        if self.point_metadata and (
            self.header is not None
            or tuple(item[1] for item in self.point_metadata)
            != tuple(node["ids"] for node, _ in rows)
        ):
            raise ValueError("Incompatible point provenance IDs")

    @classmethod
    def from_file(
        cls,
        path,
        *,
        format,
        coordinates,
        quantities,
        missing,
        expected_rows,
        line_limit,
        coordinate_tolerance=None,
    ):
        """Read a local file under an independently declared result schema.

        Parameters
        ----------
        path : path-like
            Local text file (UTF-8).
        format : {'csv', 'gdf'}
            Explicit layout; coefficient and archive formats are unsupported.
        coordinates, quantities : mapping
            Ordered named unit declarations. GDF requires longitude and
            latitude in degrees, followed by the single declared functional.
        missing : str or None
            CSV sentinel or None for the GDF header's own gap declaration.
        expected_rows, line_limit : int
            Independent exact row count and positive character budget per
            record. GDF additionally checks the declared sample support.
        coordinate_tolerance : float or None
            Explicit GDF sample-position matching tolerance in degrees.

        Returns
        -------
        EvaluationResult
            Source-ordered coordinates, IDs, values and available provenance.
        """
        if (
            type(expected_rows) is not int
            or expected_rows < 0
            or type(line_limit) is not int
            or line_limit <= 0
        ):
            raise ValueError("Invalid independent row count or record budget")
        with open(path, encoding="utf-8", newline="") as stream:
            if format == "csv" and coordinate_tolerance is None:
                rows = _read_field_exchange(
                    stream,
                    coordinates=coordinates,
                    quantities=quantities,
                    missing=missing,
                    expected_rows=expected_rows,
                    line_limit=line_limit,
                )
                return cls(coordinates, quantities, rows, missing)
            if format == "gdf" and missing is None:
                header, rows = _read_gdf(
                    stream,
                    coordinates,
                    quantities,
                    expected_rows,
                    line_limit,
                    coordinate_tolerance,
                )
                return cls(
                    coordinates,
                    quantities,
                    rows,
                    None,
                    header,
                    coordinate_tolerance=coordinate_tolerance,
                )
        raise ValueError("Unsupported result format or declaration")

    @classmethod
    def from_points(cls, table, channels, *, units, coordinates, missing, mask_reasons):
        """Join PointTable channels by evaluation ID, preserving point provenance."""
        if not isinstance(table, PointTable):
            raise TypeError("Expected PointTable")
        stream = StringIO(newline="")
        count, metadata = table.write_results(
            stream,
            channels,
            units=units,
            coordinates=coordinates,
            missing=missing,
            mask_reasons=mask_reasons,
        )
        stream.seek(0)
        rows = _read_field_exchange(
            stream,
            coordinates=coordinates,
            quantities=units,
            missing=missing,
            expected_rows=count,
        )
        return cls(coordinates, units, rows, missing, point_metadata=metadata)

    @classmethod
    def from_grid(
        cls, blocks, columns, *, coordinates, quantities, missing, expected_rows
    ):
        """Join explicit grid result blocks, retaining the original flat IDs."""
        stream = StringIO(newline="")
        _field_exchange(
            stream,
            (_grid_results(blocks, columns, quantities=quantities),),
            coordinates=coordinates,
            quantities=quantities,
            missing=missing,
            expected_rows=expected_rows,
        )
        stream.seek(0)
        rows = _read_field_exchange(
            stream,
            coordinates=coordinates,
            quantities=quantities,
            missing=missing,
            expected_rows=expected_rows,
        )
        return cls(coordinates, quantities, rows, missing)

    def _write_gdf(self, stream):
        header = self.header
        gap = _gdf_schema(
            header,
            self.coordinates,
            self.quantities,
            len(self.rows),
            self.coordinate_tolerance,
        )
        # Re-read the retained header to avoid emitting contradictory metadata.
        if read_gdf_header(iter(header.lines)) != header or not header.lines[
            -1
        ].endswith(("\n", "\r")):
            raise ValueError("Inconsistent retained GDF header")
        stream.writelines(header.lines)
        seen = set()
        unit = self.quantities[header.functional]
        geometry = _geometry(header, self.coordinate_tolerance)
        for i, (node, values) in enumerate(self.rows):
            if node["ids"] != str(i) or len(values) != 1:
                raise ValueError("GDF cannot encode arbitrary IDs or extra fields")
            lon = _decimal(repr(float(node["longitude"].m_as(u.deg))))
            lat = _decimal(repr(float(node["latitude"].m_as(u.deg))))
            index = _gdf_index(header.shape, geometry, lon, lat)
            if index in seen:
                raise ValueError("Duplicate GDF sample")
            seen.add(index)
            value = values[0]
            if bool(node["missing"]) != (value is None):
                raise ValueError("Inconsistent GDF missing flag")
            if value is None:
                if gap is None:
                    raise ValueError("GDF header has no gap declaration")
                token = gap
            else:
                token = repr(float(value.m_as(unit)))
                _decimal(token)
                if gap is not None and float(token) == float(gap):
                    raise ValueError("GDF scalar collides with declared gap")
            stream.write(f"{lon!r} {lat!r} {token}\n")

    def to_file(self, path, *, format, allow_metadata_loss=False):
        """Atomically write the native result format to a local text file.

        Parameters
        ----------
        path : path-like
            Destination. Existing contents are replaced only after complete
            successful encoding and flushing.
        format : {'csv', 'gdf'}
            The object's own layout. Cross-format conversions are not inferred.
        allow_metadata_loss : bool, optional
            Explicit permission to omit original point provenance and mask
            reasons, which the CSV layout cannot encode. Default False.

        Returns
        -------
        int
            Number of emitted data rows.
        """
        if (
            type(allow_metadata_loss) is not bool
            or format != ("gdf" if self.header is not None else "csv")
            or self.point_metadata
            and not allow_metadata_loss
        ):
            raise ValueError("Incompatible format or unacknowledged provenance loss")
        path = Path(path)
        temporary = None
        try:
            with NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="",
                dir=path.parent,
                prefix=f".{path.name}.",
                delete=False,
            ) as stream:
                temporary = Path(stream.name)
                if format == "gdf":
                    self._write_gdf(stream)
                else:
                    _field_exchange(
                        stream,
                        (self.rows,),
                        coordinates=self.coordinates,
                        quantities=self.quantities,
                        missing=self.missing,
                        expected_rows=len(self.rows),
                    )
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return len(self.rows)
