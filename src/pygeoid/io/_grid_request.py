"""Versioned offline rectangular geometry, independent of field evaluation."""

from dataclasses import dataclass, field

import numpy as np

from ._grid_axes import _grid_axes, _GridAxes
from ._grid_nodes import _grid_nodes


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class GridRequest:
    """Resolve an explicit, versioned rectangular sampling request.

    Parameters
    ----------
    west, east, south, north : number or str
        Requested bounds in decimal degrees. Defaults for version 1 are
        0, 360, -90 and 90, respectively. Strings retain exact decimal
        declarations. Longitudes increase eastwards.
    step : number, str or tuple, optional
        Positive spacing in degrees, one common value or a (longitude,
        latitude) pair. Version 1 defaults to 1 degree.
    latitude_order : {'ascending', 'descending'}
        Explicit order of the latitude rows; no service order is assumed.
    registration : {'node', 'centre'}, optional
        Version 1 defaults to node registration. Centres require complete
        cells and an explicit dropped seam.
    endpoint : {'require-aligned', 'inclusive', 'exclusive'}, optional
        Version 1 requires aligned endpoints by default. For an unaligned
        node grid explicitly choose inclusive (last node not beyond the
        bound) or exclusive (omit an aligned terminal node). Neither
        choice invents an intermediate spacing or extrapolates a sample.
    seam : {'keep', 'drop'}, optional
        Version 1 retains the repeated full-circle meridian.
    wrap : {'none', 'cross-antimeridian', 'minus180'}, optional
        Version 1 does not wrap. To cross the antimeridian explicitly
        select unwrapped eastward values or the [-180, 180) display range.
    max_nodes : int, optional
        Local allocation limit, default 1,000,000 for version 1. This is
        not a limit declared by a remote service.
    version : int, optional
        Geometry convention version, currently 1.

    Notes
    -----
    Version 1 is an offline convention. ICGEM documents eastward global
    limits and the repeated seam (FAQ question 22); this is not a claim
    of live-service parity, particularly for nondividing spacing or
    traversal order. Requested bounds and spacing remain distinct from
    realised binary64 axes and unwrapped sample limits. Field quantities,
    reference frames and epochs belong to subsequent evaluation.

    Examples
    --------
    >>> from pygeoid.io._grid_request import GridRequest
    >>> request = GridRequest(west=170, east=-170, south=-1, north=1,
    ...     step=(10, 1), latitude_order="descending", wrap="minus180")
    >>> request.requested
    (170, -170, -1, 1)
    >>> request.longitude.tolist(), request.latitude.tolist()
    ([170.0, -180.0, -170.0], [1.0, 0.0, -1.0])
    >>> request.sampled_unwrapped
    (170.0, 190.0, -1.0, 1.0)
    """

    latitude_order: str
    west: object = 0
    east: object = 360
    south: object = -90
    north: object = 90
    step: object = 1
    registration: str = "node"
    endpoint: str = "require-aligned"
    seam: str = "keep"
    wrap: str = "none"
    max_nodes: int = 1_000_000
    version: int = 1
    _axes: _GridAxes = field(init=False, repr=False)
    spacing: tuple = field(init=False)

    def __post_init__(self):
        if type(self.version) is not int or self.version != 1:
            raise ValueError("Unsupported grid request version")
        steps = self.step if isinstance(self.step, tuple) else (self.step, self.step)
        if len(steps) != 2:
            raise ValueError("Expected one step or a longitude/latitude pair")
        if any(
            not np.isscalar(x)
            for x in (self.west, self.east, self.south, self.north, *steps)
        ) or any(
            not isinstance(x, str)
            for x in (
                self.registration,
                self.latitude_order,
                self.endpoint,
                self.seam,
                self.wrap,
            )
        ):
            raise ValueError("Expected scalar angles and explicit string choices")
        axes = _grid_axes(
            self.west,
            self.east,
            self.south,
            self.north,
            *steps,
            registration=self.registration,
            latitude_order=self.latitude_order,
            endpoint=self.endpoint,
            seam=self.seam,
            wrap=self.wrap,
            max_nodes=self.max_nodes,
        )
        # Store immutable axis buffers: a frozen dataclass alone does not
        # prevent modifications to ordinary NumPy arrays.
        lon, lat = (
            np.frombuffer(values.tobytes(), dtype=values.dtype)
            for values in (axes.longitude, axes.latitude)
        )
        object.__setattr__(
            self, "_axes", _GridAxes(axes.requested, lon, lat, axes.sampled_unwrapped)
        )
        object.__setattr__(self, "spacing", tuple(steps))

    @property
    def requested(self):
        """Requested (west, east, south, north) limits in degrees."""
        return self._axes.requested

    @property
    def longitude(self):
        """Read-only realised east longitude coordinates in degrees."""
        return self._axes.longitude.view()

    @property
    def latitude(self):
        """Read-only realised latitude coordinates in requested row order."""
        return self._axes.latitude.view()

    @property
    def sampled_unwrapped(self):
        """Realised west, east, south and north limits before wrapping."""
        return self._axes.sampled_unwrapped

    def blocks(self, height, *, block_size, mask=None):
        """Yield existing labelled grid blocks without field evaluation.

        Parameters
        ----------
        height : pint.Quantity
            Explicit scalar ellipsoidal height or one height per grid node.
        block_size : int
            Positive row-major block size.
        mask : array-like of bool, optional
            One missing flag per grid node, in realised row/column order.

        Returns
        -------
        iterator
            Bounded dictionaries with labels, ordered coordinates,
            unwrapped longitude, heights and missing flags.
        """
        return _grid_nodes(self._axes, height, block_size=block_size, mask=mask)
