"""Labelled point tables and their ordered scalar field exports."""

from dataclasses import dataclass

from thegeodesy.fields import FieldSites

from ._point_input import _point_input
from ._point_results import _stream_point_results
from ._point_rows import _PointRow


@dataclass(frozen=True, slots=True)
class PointTable:
    """Keep decoded point records alongside their labelled evaluation sites.

    Parameters
    ----------
    rows : iterable of _PointRow
        Decoded records in source order, with angles in degrees and
        ellipsoidal heights in metres. Omitted heights remain None.
    sites : FieldSites
        Corresponding evaluation supports in the same order. Physical
        source line numbers, not station names, are the evaluation IDs.

    Notes
    -----
    Construct from a stream with :meth:`from_stream`. The table does not
    choose fields, apply gravity corrections or infer a reference surface.
    Original longitude values are retained without wrapping.
    """

    rows: tuple[_PointRow, ...]
    sites: FieldSites

    def __post_init__(self):
        rows = tuple(self.rows)
        if not rows or any(not isinstance(row, _PointRow) for row in rows):
            raise ValueError("Expected decoded point rows")
        if (
            not isinstance(self.sites, FieldSites)
            or tuple(str(row.row) for row in rows) != self.sites.ids
        ):
            raise ValueError("Point rows and sites must have the same ordered IDs")
        object.__setattr__(self, "rows", rows)

    @classmethod
    def from_stream(
        cls,
        stream,
        *,
        roles,
        angle_unit,
        height_unit,
        delimiter,
        longitude_bounds,
        duplicate_ids,
        ellipsoid,
        frame,
        epoch,
        missing_height,
        max_rows,
        line_limit,
    ):
        """Read a point table with explicit column and spatial declarations.

        Parameters
        ----------
        stream : iterable of str
            Text rows; blank lines count towards the source line budget.
        roles : iterable of str
            Ordered column names: latitude, longitude, optionally id
            and height. The coordinate and identifier order is explicit.
        angle_unit, height_unit : pint.Unit
            Degrees or radians, and metres or kilometres, respectively.
        delimiter : str
            Whitespace, comma, semicolon or tab (use 'whitespace' for
            arbitrary whitespace).
        longitude_bounds : pair of float
            Inclusive longitude limits in degrees, e.g. (-180, 180)
            or (0, 360), even for radian input.
        duplicate_ids : str
            'allow' or 'reject' repeated source identifiers.
        ellipsoid : Ellipsoid
            References the supplied ellipsoidal heights.
        frame : str
            Position reference frame.
        epoch : Epoch
            Coordinate epoch with explicit time scale.
        missing_height : pint.Quantity or None
            A scalar length for evaluation of omitted heights, or None
            to reject omissions. Does not replace the original missing
            height in the decoded record.
        max_rows, line_limit : int
            Positive budgets for physical source lines and characters
            per line.

        Returns
        -------
        PointTable
            Original decoded rows and corresponding evaluation sites.

        Examples
        --------
        >>> from io import StringIO
        >>> from thegeodesy import u
        >>> from thegeodesy.geometry import Ellipsoid
        >>> from thegeodesy.referencing import Epoch
        >>> table = PointTable.from_stream(
        ...     StringIO("001 230 10\\n"), roles=("id", "longitude", "latitude"),
        ...     angle_unit=u.deg, height_unit=u.m, delimiter="whitespace",
        ...     longitude_bounds=(0, 360), duplicate_ids="reject",
        ...     ellipsoid=Ellipsoid("S", "Earth", 2*u.m, 0), frame="F",
        ...     epoch=Epoch(2451545, scale="tt"), missing_height=0*u.m,
        ...     max_rows=10, line_limit=100)
        >>> table.sites.ids, table.rows[0].identifier
        (('1',), '001')
        >>> float(table.rows[0].longitude), table.rows[0].height is None
        (230.0, True)
        """
        rows, sites = _point_input(
            stream,
            roles=roles,
            angle_unit=angle_unit,
            height_unit=height_unit,
            delimiter=delimiter,
            longitude_bounds=longitude_bounds,
            duplicate_ids=duplicate_ids,
            ellipsoid=ellipsoid,
            frame=frame,
            epoch=epoch,
            missing_height=missing_height,
            max_rows=max_rows,
            line_limit=line_limit,
        )
        return cls(rows, sites)

    def write_results(
        self, stream, channels, *, units, coordinates, missing, mask_reasons
    ):
        """Write supplied scalar functional channels in original source order.

        Parameters
        ----------
        stream : writable text stream
            Destination of the existing field exchange CSV.
        channels : mapping of str to ObservationVector
            Labelled scalar results for exactly these evaluation IDs,
            independently of the order in each channel.
        units : mapping of str to pint.Unit
            Requested channels and units, in output column order.
        coordinates : mapping of str to pint.Unit
            Selected original latitude, longitude and/or height columns.
        missing : str
            Explicit missing marker in the exchange output.
        mask_reasons : mapping of str to mapping of str to str
            Nonempty reasons keyed by channel and masked evaluation ID.

        Returns
        -------
        count : int
            Number of rows emitted.
        metadata : tuple
            Original decoded row, evaluation ID and channel-to-mask-reason
            mapping for each row. Station labels and missing input heights
            are retained, including when a fallback height was evaluated.

        Notes
        -----
        Values are not evaluated or converted between physical functionals
        here. The CSV uses unique source-line IDs; original station labels
        and mask reasons are preserved separately in the returned metadata.
        """
        return _stream_point_results(
            stream,
            self.rows,
            self.sites,
            channels,
            units=units,
            coordinates=coordinates,
            missing=missing,
            mask_reasons=mask_reasons,
        )
