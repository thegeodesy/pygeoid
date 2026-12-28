"""Gravity sampled along profiles or over a region."""

from dataclasses import dataclass

import numpy as np
from thegeodesy import u
from thegeodesy.data import DatasetFile, ObservationVector
from thegeodesy.metrology import Quantity, magnitude_in
from thegeodesy.referencing.heights import Height


@dataclass(frozen=True, slots=True, eq=False)
class GravitySurvey:
    """Pair observed gravity with its geographic coordinates in file order.

    Parameters
    ----------
    gravity : ObservationVector
        Downward acceleration, one observation per ID, before subtraction
        of a normal field. A mask excludes rows without removing them.
    latitude, longitude : Quantity
        Geodetic angles of shape (n,), positive north and east. Longitudes
        retain the supplied convention in [-180, 180] or [0, 360) degrees.
    height : Height
        Signed heights of shape (n,) in a declared vertical reference.
    processing : str
        Interpretation of the measured values and known prior processing.
    source : DatasetFile, optional
        Identity of the original edition where available.

    Notes
    -----
    Row IDs identify observations. Repeated coordinates do not establish
    common station identity. No change of frame or datum is implied.
    """

    gravity: ObservationVector
    latitude: Quantity
    longitude: Quantity
    height: Height
    processing: str
    source: DatasetFile | None = None

    def __post_init__(self):
        if not isinstance(self.gravity, ObservationVector):
            raise TypeError("Supply an observation vector of gravity")
        if not isinstance(self.height, Height):
            raise TypeError("Declare a height reference")
        if not isinstance(self.processing, str) or not self.processing.strip():
            raise ValueError("Describe the gravity processing")
        if self.source is not None and not isinstance(self.source, DatasetFile):
            raise TypeError("Expected a dataset file")
        if not all(isinstance(x, Quantity) for x in (self.latitude, self.longitude)):
            raise TypeError("Supply geographic angles as metrology quantities")

        g = magnitude_in(self.gravity.values.nominal, u.mGal)
        lat = magnitude_in(self.latitude.nominal, u.deg)
        lon = magnitude_in(self.longitude.nominal, u.deg)
        if any(x.shape != g.shape for x in (lat, lon, self.height.values.nominal)):
            raise ValueError("Expected one latitude, longitude and height per reading")
        if np.any((lat < -90) | (lat > 90)) or np.any((lon < -180) | (lon >= 360)):
            raise ValueError("Geographic coordinate out of range")
        if np.any(lon < 0) and np.any(lon > 180):
            raise ValueError("Use one longitude convention")
        if not np.isfinite(g).all() or np.any(g <= 0):
            raise ValueError("Supply positive downward gravity")
