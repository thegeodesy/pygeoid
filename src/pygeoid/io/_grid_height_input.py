"""Align supplied heights to explicit rectangular evaluation node identities."""

from collections.abc import Mapping, Set
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from scipy.sparse import csr_matrix
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.metrology import Quantity, magnitude_in, propagate

from ._grid_request import GridRequest


@dataclass(frozen=True, slots=True, eq=False)
class _GridHeightInput:
    """Retain labelled supplied heights on the declared grid node support.

    Attributes
    ----------
    request : GridRequest
        Original geometry, registration, wrapping and order declaration.
    samples : ObservationVector
        One row per original grid evaluation ID in latitude-major order,
        in metres. Source responses and supplied masked values are retained.
        An absent, explicitly masked row has a zero placeholder, not an
        observed height.
    height : pint.Quantity
        Nominal heights in metres, shaped for `GridRequest.blocks`.
        This is not a propagated uncertainty calculation; measured values
        remain available in `samples`.
    mask : numpy.ndarray
        Boolean missing flags in the same two-dimensional shape.
    """

    request: GridRequest
    samples: ObservationVector

    @property
    def shape(self):
        """Return the original latitude and longitude axis lengths."""
        return len(self.request.latitude), len(self.request.longitude)

    @property
    def height(self):
        """Return a detached nominal metre array for grid block evaluation."""
        return self.samples.values.nominal.m_as(u.m).reshape(self.shape).copy() * u.m

    @property
    def mask(self):
        """Return the original missing flags reshaped for grid blocks."""
        return np.asarray(self.samples.mask, dtype=bool).reshape(self.shape).copy()


def _grid_height_input(request, samples, *, mask=None):
    """Align an explicit height table without changing the grid geometry.

    Parameters
    ----------
    request : GridRequest
        Existing realised rectangular grid request.
    samples : ObservationVector or iterable
        Labelled scalar height samples. An ObservationVector uses canonical
        string evaluation IDs (zero-based row-major indices). Alternatively
        supply ordered pairs (evaluation ID, scalar height in length units),
        using integer or canonical string IDs. Input order may differ from
        grid order. A measured Quantity retains its signed source responses.
    mask : array-like of bool, optional
        Explicitly unavailable grid nodes, with shape (latitude, longitude).
        Default: every node is active. A missing or masked sample is only
        permitted at a node already declared unavailable by this mask.

    Returns
    -------
    _GridHeightInput
        Original request, aligned labelled measurements, and detached nominal
        height and mask arrays suitable for the existing `blocks` method.

    Raises
    ------
    TypeError, ValueError
        For incompatible geometry, unlabelled, duplicate or foreign IDs,
        invalid heights, or an absent or masked active node.

    Notes
    -----
    The labels are evaluation IDs, not physical IDs or coordinate pairs.
    Both retained seam copies (including coincident wrapped longitudes)
    require separate active rows. No matching by coordinate, interpolation,
    averaging, vertical reference conversion or inference of zero heights
    is performed. The caller declares the height reference; this operation
    aligns the values only. Numeric zero in an active row is an observation.

    Examples
    --------
    >>> request = GridRequest(west=0, east=360, south=0, north=0,
    ...     step=180, latitude_order="ascending")
    >>> aligned = _grid_height_input(request, [(2, 2*u.m), (0, 0*u.m),
    ...                                       (1, -1*u.m)])
    >>> aligned.samples.ids
    ('0', '1', '2')
    >>> aligned.height.m_as(u.m).tolist()
    [[0.0, -1.0, 2.0]]
    >>> block = next(request.blocks(aligned.height, block_size=3,
    ...                            mask=aligned.mask))
    >>> block['physical_id'].tolist(), block['height'].m_as(u.m).tolist()
    ([0, 1, 0], [0.0, -1.0, 2.0])
    """
    if not isinstance(request, GridRequest):
        raise TypeError("Expected a declared GridRequest")
    if np.ma.isMaskedArray(mask):
        raise ValueError("Expected explicit unmasked Boolean grid flags")
    # Use the existing block geometry and validation, including its labels
    # and mask. Do not use physical_id, which aliases a retained seam.
    ids, flags = [], []
    for block in request.blocks(0 * u.m, block_size=4096, mask=mask):
        ids.extend(map(str, block["ids"]))
        flags.extend(map(bool, block["missing"]))
    positions = {key: i for i, key in enumerate(ids)}

    def index(key):
        if isinstance(key, Integral) and not isinstance(key, (bool, np.bool_)):
            key = str(int(key))
        if not isinstance(key, str) or key not in positions:
            raise ValueError("Unknown or noncanonical grid evaluation ID")
        return positions[key]

    if isinstance(samples, ObservationVector):
        destinations = [index(key) for key in samples.ids]
        measured = samples.values.to(u.m)
        sample_mask = samples.mask
    else:
        if isinstance(samples, (str, bytes, Mapping, Set)):
            raise ValueError("Expected an ordered labelled height table")
        destinations, values = [], []
        seen = set()
        for key, value in samples:
            i = index(key)
            if i in seen:
                raise ValueError("Duplicate grid evaluation ID")
            seen.add(i)
            raw = magnitude_in(
                value.nominal if isinstance(value, Quantity) else value, u.m
            )
            if (
                np.ndim(raw) != 0
                or np.ma.is_masked(raw)
                or np.asarray(raw).dtype.kind not in "fiu"
                or not np.isfinite(float(raw))
            ):
                raise ValueError("Expected one finite real height per node")
            destinations.append(i)
            values.append(
                value.to(u.m)
                if isinstance(value, Quantity)
                else Quantity.exact(float(raw) * u.m)
            )
        measured = Quantity.stack(values) if values else None
        sample_mask = (False,) * len(destinations)

    if len(set(destinations)) != len(destinations):
        raise ValueError("Duplicate grid evaluation ID")
    active_samples = {
        i for i, absent in zip(destinations, sample_mask, strict=True) if not absent
    }
    if any(not absent and i not in active_samples for i, absent in enumerate(flags)):
        raise ValueError("Missing active grid height")
    nominal = np.zeros(len(ids))
    if measured is None:
        aligned = Quantity.exact(nominal * u.m)
    else:
        nominal[destinations] = measured.nominal.m_as(u.m)
        # A sparse row selector reorders supplied values and retains known
        # and unresolved signed uncertainty sources. Absent masked rows
        # contribute neither a physical sample nor a source response.
        selector = csr_matrix(
            (np.ones(len(destinations)), (destinations, np.arange(len(destinations)))),
            shape=(len(ids), len(destinations)),
        )
        aligned = propagate(nominal * u.m, (measured, selector))
    return _GridHeightInput(request, ObservationVector(ids, aligned, flags))
