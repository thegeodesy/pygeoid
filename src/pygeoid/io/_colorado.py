"""Original gravity observations from the NGS Colorado experiment."""

from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from typing import ClassVar

import numpy as np
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.metrology import Quantity
from thegeodesy.referencing.heights import Height, VerticalReference

from pygeoid.models import GravitySurvey

from ._catalogue import datasets

_LAND = ("colorado.land", "ngs-2021")
_MS05 = ("colorado.ms05", "median-debiased-1hz")
_LAND_HEIGHT = VerticalReference(
    "orthometric", "Colorado land MSL (unspecified datum)", None
)
_MS05_HEIGHT = VerticalReference("ellipsoidal", "MS05 IGS08", None)


def _edition(key):
    return next(d for d in datasets("colorado") if (d.file.id, d.file.edition) == key)


def _ascii_digits(value):
    return isinstance(value, str) and value.isascii() and value.isdigit()


def _check_land_metadata(survey, year, row):
    if not _ascii_digits(survey):
        raise ValueError(f"Invalid survey ID on land row {row}")
    if (
        not _ascii_digits(year)
        or len(year) != 4
        or (year != "9999" and not "1000" <= year <= "2021")
    ):
        raise ValueError(f"Invalid year on land row {row}")


@dataclass(frozen=True, slots=True)
class ColoradoLand:
    """Terrestrial readings and survey metadata in original row order.

    `survey_ids` holds the original text labels, including survey 9999.
    `year_codes` retains the four-digit fields. Use `years` for analysis.
    """

    readings: GravitySurvey
    survey_ids: tuple[str, ...]
    year_codes: tuple[str, ...]

    def __post_init__(self):
        if not isinstance(self.readings, GravitySurvey):
            raise TypeError("Expected paired survey readings")
        if self.readings.height.reference != _LAND_HEIGHT:
            raise ValueError("Expected orthometric land heights")
        if self.readings.source != _edition(_LAND).file:
            raise ValueError("Expected the Colorado land edition")
        if not isinstance(self.survey_ids, tuple) or not isinstance(
            self.year_codes, tuple
        ):
            raise TypeError("Supply immutable tuples of survey IDs and year codes")

        ids = self.readings.gravity.ids
        if len(self.survey_ids) != len(ids) or len(self.year_codes) != len(ids):
            raise ValueError("Expected one survey and year per observation")
        for index, (key, survey, year) in enumerate(
            zip(ids, self.survey_ids, self.year_codes, strict=True), 1
        ):
            _check_land_metadata(survey, year, index)
            if key != f"{survey}/{index}":
                raise ValueError(f"Invalid survey ID on land row {index}")

    @property
    def years(self):
        """Return integer survey years with None for each unknown year."""
        return tuple(None if code == "9999" else int(code) for code in self.year_codes)


def _original(path, key):
    dataset = _edition(key)
    verified = dataset.verify_local(path)
    with verified.open("rb") as stream:
        data = stream.read(dataset.file.size + 1)
    # Bind the parsed snapshot even if another writer replaces the file.
    if sha256(data).hexdigest() != dataset.file.sha256:
        raise ValueError(f"{dataset.file.id} changed after verification")
    return dataset.file, data.decode("ascii").splitlines()


def _measurements(rows, ids, source, reference, processing):
    def column(values, unit, name):
        return Quantity(values * unit, name=f"{source.id} {name}")

    lat, lon, height, gravity = np.asarray(rows, dtype=float).T
    return GravitySurvey(
        ObservationVector(ids, column(gravity, u.mGal, "gravity")),
        column(lat, u.deg, "latitude"),
        column(lon, u.deg, "longitude"),
        Height(column(height, u.m, "height"), reference),
        processing,
        source,
    )


def read_colorado_land(path):
    """Read all terrestrial gravity observations from the NGS Colorado file.

    Parameters
    ----------
    path : path-like
        Local original of ``colorado.land``, edition ``ngs-2021``. Supply
        the path returned by `fetch_datasets` or a copy under any name.

    Returns
    -------
    ColoradoLand
        Survey IDs, years and paired readings. Observation IDs combine
        the original survey label, including leading zeros, with the
        one-based file row. The year code 9999 denotes an unknown year.
        Uncertainties and permanent tide convention remain unknown.

    Raises
    ------
    OSError, ValueError
        If the file is missing, has changed or cannot be interpreted.
        Reading is offline and leaves the original file intact.

    Notes
    -----
    The NGS readme describes anomalies but lists gravity in column four.
    Its magnitude (about 979000 mGal) supports observed gravity. Keep this
    interpretation explicit. Preserve north and east degrees, orthometric
    heights above mean sea level in metres and downward gravity in mGal.
    No normal gravity or other correction is applied.

    References
    ----------
    NGS (2021), Colorado 1 cm Geoid Experiment, surface gravity, item 1.
    https://geodesy.noaa.gov/GEOID/research/co-cm-experiment/readme.pdf
    """
    source, lines = _original(path, _LAND)
    rows, surveys, codes, ids = [], [], [], []
    for index, line in enumerate(lines, 1):
        fields = line.split()
        if len(fields) != 6:
            raise ValueError(f"Expected six fields on land row {index}")
        survey, year = fields[4:]
        rows.append(fields[:4])
        surveys.append(survey)
        codes.append(year)
        ids.append(f"{survey}/{index}")

    readings = _measurements(
        rows,
        ids,
        source,
        _LAND_HEIGHT,
        "Column 4 interpreted as observed gravity in mGal despite the "
        "free-air anomaly description in the NGS readme.",
    )
    return ColoradoLand(readings, tuple(surveys), tuple(codes))


_MS05_HEADER = "block,line,time(YYYYMMDDHHMMSS.SSS),lat(deg),lon(deg),h(m),g (mGal)"


def _ms05_id(line, label):
    if not _ascii_digits(line):
        raise ValueError(f"Invalid MS05 flight line {line!r}")
    if not _ascii_digits(label) or len(label) != 17:
        raise ValueError(f"Expected 17 digits in the MS05 timestamp {label!r}")

    # Validate the original civil fields without rolling hour 24 into tomorrow.
    try:
        datetime(
            int(label[:4]),
            int(label[4:6]),
            int(label[6:8]),
            int(label[8:10]),
            int(label[10:12]),
            int(label[12:14]),
            int(label[14:]) * 1000,
        )
    except ValueError as exc:
        raise ValueError(f"Invalid MS05 timestamp {label} on line {line}") from exc
    return f"{line}/{label}"


@dataclass(frozen=True, slots=True)
class GravDMS05:
    """Airborne readings with the original block, line and time identifiers.

    Each of `line_ids` and `time_labels` holds one text field per reading.
    The 17 digits YYYYMMDDHHMMSSsss include three millisecond digits.
    Hours run from 00 to 23. The labels have no implicit time scale.
    Observation IDs combine line and time, so two lines may share a label.
    """

    readings: GravitySurvey
    line_ids: tuple[str, ...]
    time_labels: tuple[str, ...]
    block: ClassVar[str] = "MS05"

    def __post_init__(self):
        if not isinstance(self.readings, GravitySurvey):
            raise TypeError("Expected paired survey readings")
        if self.readings.height.reference != _MS05_HEIGHT:
            raise ValueError("Expected ellipsoidal flight heights in IGS08")
        if self.readings.source != _edition(_MS05).file:
            raise ValueError("Expected the MS05 edition")
        if not isinstance(self.line_ids, tuple) or not isinstance(
            self.time_labels, tuple
        ):
            raise TypeError("Supply immutable tuples of line IDs and time labels")

        ids = self.readings.gravity.ids
        if len(self.line_ids) != len(ids) or len(self.time_labels) != len(ids):
            raise ValueError("Expected one line and time per observation")
        for key, line, label in zip(ids, self.line_ids, self.time_labels, strict=True):
            if key != _ms05_id(line, label):
                raise ValueError("MS05 line or time does not match the observation ID")


def read_gravd_ms05(path):
    """Read GRAV-D MS05 gravity at flight altitude for the Colorado experiment.

    Parameters
    ----------
    path : path-like
        Local original of ``colorado.ms05``, edition ``median-debiased-1hz``.
        The file is checked against the catalogue offline.

    Returns
    -------
    GravDMS05
        All rows in file order, with original line and time labels, IGS08
        latitude and longitude in degrees north and east, ellipsoidal
        height in metres and downward gravity in mGal. Uncertainties and
        the permanent tide convention remain unspecified.

    Raises
    ------
    OSError, ValueError
        For an inaccessible or altered file, invalid fields (including
        civil dates and times) or a repeated pair of flight line and
        exact 17-digit time label. Different lines may share a label.

    Notes
    -----
    NGS supplied data after maximum median debiasing and 1 Hz resampling.
    The rate is nominal. Time gaps are preserved without interpolation.
    No further processing is applied. The header shows a decimal point
    before the milliseconds but the data contain uninterrupted digits.
    Hours run from 00 to 23. Midnight is 00:00:00.000 on the new date.
    Preserve the digits as text without conversion to floating point or UTC.

    References
    ----------
    Wang et al. (2021), Colorado geoid computation experiment, section 2.1
    and Table 1, https://doi.org/10.1007/s00190-021-01567-9
    """
    source, lines = _original(path, _MS05)
    if len(lines) < 2 or lines[0].rstrip() != _MS05_HEADER:
        raise ValueError("Expected the MS05 header and observations")

    rows = np.empty((len(lines) - 1, 4))
    flights, labels, ids = [], [], []
    for index in range(len(rows)):
        fields = lines[index + 1].split(",")
        if len(fields) != 7 or fields[0] != GravDMS05.block:
            raise ValueError(f"Invalid block or fields on MS05 row {index + 2}")
        flight, label = fields[1:3]
        flights.append(flight)
        labels.append(label)
        ids.append(f"{flight}/{label}")
        rows[index] = fields[3:]

    readings = _measurements(
        rows,
        ids,
        source,
        _MS05_HEIGHT,
        "GRAV-D MS05 gravity after maximum median debiasing and resampling at 1 Hz.",
    )
    return GravDMS05(readings, tuple(flights), tuple(labels))
