"""Original gravity observations from the NGS Colorado experiment."""

import re
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from typing import ClassVar

import numpy as np
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.metrology import Quantity
from thegeodesy.referencing.heights import Height, VerticalReference

from pygeoid.models import GravitySurvey

from ._catalogue import Dataset, VerifiedDataset, datasets
from ._editions import _LAND, _MS05, _approved

_LAND_HEIGHT = VerticalReference(
    "orthometric", "Colorado land MSL (unspecified datum)", None
)
_MS05_HEIGHT = VerticalReference("ellipsoidal", "MS05 IGS08", None)
_LAND_CONVENTION = "Column 4 interpreted as observed gravity in mGal"
_MS05_CONVENTION = "maximum median debiasing and resampling at 1 Hz"
_LAND_PROCESSING = (
    f"{_LAND_CONVENTION} despite the free-air anomaly description in the NGS readme."
)
_MS05_PROCESSING = f"GRAV-D MS05 gravity after {_MS05_CONVENTION}."


# A location is one opaque token. A copy timestamp describes the copy only.
_PROVENANCE_NOTE = re.compile(
    r"Original (?:bytes|mGal values|time labels|values|labels|records"
    r"|(?:survey|line|observation) IDs|year codes) retained"
    r"|(?:Source|Original|Copy|Archive|Checksum|SHA-?256) (?:checked|verified|retained)"
    r"|(?:Archived (?:at|in)|Source:|Source path:|Archive:|Copied from) \S+"
    r"|Copied \S+(?: (?:to \S+|at \d{2}:\d{2}(?::\d{2})? UTC))?",
    re.IGNORECASE,
)


def _retains_convention(readings, description, convention):
    """Accept one full or concise processing clause and only provenance notes."""
    statements = " ".join(readings.processing.split()).removesuffix(".").split(". ")
    claims = (description.removesuffix("."), convention)
    height_note = f"original {readings.height.reference.kind} heights retained"
    count = 0
    for statement in statements:
        if statement in claims:
            count += 1
        elif statement.casefold() != height_note and not _PROVENANCE_NOTE.fullmatch(
            statement
        ):
            return False
    return count == 1


def _edition(key):
    matches = [d for d in datasets("colorado") if (d.file.id, d.file.edition) == key]
    if len(matches) != 1:
        raise ValueError(
            f"Unsupported Colorado reader edition {key!r}: expected one active entry"
        )
    return matches[0]


def _local_original(path, key):
    entry = _edition(key)
    return VerifiedDataset(entry, entry.verify_local(path))


def _verified_original(item, key):
    if not isinstance(item, VerifiedDataset) or not isinstance(item.dataset, Dataset):
        raise TypeError("Expected a VerifiedDataset with catalogue metadata")
    entry = _approved(key)
    if item.dataset != entry:
        raise ValueError(f"{key[0]}: expected the approved edition and metadata")

    # Both shared verifiers return canonical absolute paths. Refuse a
    # redirection before verification or while resolving the local name.
    path = Path(item.path)
    if path.resolve() != path or entry.verify_local(path) != path:
        raise ValueError(f"{entry.file.id}: symbolic link in verified input path")
    return VerifiedDataset(entry, path)


def _matches_source(source, key):
    # Check the saved pin first. Path readers also accept the exact active pin.
    return source == _approved(key).file or source == _edition(key).file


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

    Parameters
    ----------
    readings : GravitySurvey
        Land observations with orthometric heights. Retain the land
        source and the interpretation of column four as observed gravity
        in mGal. Use separate sentences to record retained values or
        survey IDs, source or checksum verification (for example,
        "SHA-256 verified."), or copy and archive locations. A height
        retention note must refer to orthometric heights. Use a single
        token for each path, as in "Archived at archive/original.dat."
    survey_ids : tuple of str
        Original survey labels, including leading zeros and survey 9999.
    year_codes : tuple of str
        Original four-digit fields. Use `years` for analysis.
    """

    readings: GravitySurvey
    survey_ids: tuple[str, ...]
    year_codes: tuple[str, ...]

    def __post_init__(self):
        if not isinstance(self.readings, GravitySurvey):
            raise TypeError("Expected paired survey readings")
        if self.readings.height.reference != _LAND_HEIGHT:
            raise ValueError("Expected orthometric land heights")
        if not _matches_source(self.readings.source, _LAND):
            raise ValueError("Expected the Colorado land edition")
        if not _retains_convention(self.readings, _LAND_PROCESSING, _LAND_CONVENTION):
            raise ValueError("Expected the Colorado land gravity interpretation")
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


def _original(item):
    source = item.dataset.file
    with item.path.open("rb") as stream:
        if item.path.resolve() != item.path:
            raise ValueError(f"{source.id}: symbolic link in verified input path")
        data = stream.read(source.size + 1)
    # Bind the parsed snapshot even if another writer replaces the file.
    if len(data) != source.size or sha256(data).hexdigest() != source.sha256:
        raise ValueError(f"{source.id} changed after verification")
    return source, data.decode("ascii").splitlines()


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
    OSError
        If the file is missing or inaccessible.
    ValueError
        If the supported land edition is absent or ambiguous in the
        active catalogue, or the file has changed or cannot be interpreted.
        The reader never substitutes another survey.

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

    Examples
    --------
    An incomplete local copy fails verification before any rows are read.

    >>> from pathlib import Path
    >>> from tempfile import TemporaryDirectory
    >>> from pygeoid.io import read_colorado_land
    >>> with TemporaryDirectory() as folder:
    ...     path = Path(folder) / "land.dat"
    ...     path.touch()
    ...     read_colorado_land(path)  # doctest: +ELLIPSIS
    Traceback (most recent call last):
    ...
    ValueError: colorado.land: expected a regular file of ... bytes
    """
    return _read_land(_local_original(path, _LAND))


def _read_land_verified(item: VerifiedDataset) -> ColoradoLand:
    """Check the saved land edition and read its original bytes offline."""
    return _read_land(_verified_original(item, _LAND))


def _read_land(item):
    source, lines = _original(item)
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
        _LAND_PROCESSING,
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

    Parameters
    ----------
    readings : GravitySurvey
        MS05 observations with ellipsoidal heights in IGS08. Retain the
        source and the description of maximum median debiasing and 1 Hz
        resampling. Use separate sentences to record retained values or
        line IDs, source or checksum verification (for example,
        "SHA-256 verified."), or copy and archive locations. A height
        retention note must refer to ellipsoidal heights. Use a single
        token for each path, as in "Archived at archive/original.dat."
    line_ids : tuple of str
        One original line identifier per reading. Observation IDs combine
        line and time, so two lines may share a label.
    time_labels : tuple of str
        The 17 digits YYYYMMDDHHMMSSsss include three millisecond digits.
        Hours run from 00 to 23. The labels have no implicit time scale.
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
        if not _matches_source(self.readings.source, _MS05):
            raise ValueError("Expected the MS05 edition")
        if not _retains_convention(self.readings, _MS05_PROCESSING, _MS05_CONVENTION):
            raise ValueError("Expected the MS05 gravity processing")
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
    OSError
        If the file is missing or inaccessible.
    ValueError
        If the supported MS05 edition is absent or ambiguous in the
        active catalogue, the file has changed, fields are invalid
        (including civil dates and times) or a flight line and exact
        17-digit time label repeat. Different lines may share a label.
        The reader never substitutes another survey.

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

    Examples
    --------
    An empty local copy fails verification even with a plausible file name.

    >>> from pathlib import Path
    >>> from tempfile import TemporaryDirectory
    >>> from pygeoid.io import read_gravd_ms05
    >>> with TemporaryDirectory() as folder:
    ...     path = Path(folder) / "MS05.txt"
    ...     path.touch()
    ...     read_gravd_ms05(path)  # doctest: +ELLIPSIS
    Traceback (most recent call last):
    ...
    ValueError: colorado.ms05: expected a regular file of ... bytes
    """
    return _read_ms05(_local_original(path, _MS05))


def _read_ms05_verified(item: VerifiedDataset) -> GravDMS05:
    """Check the saved MS05 edition and read its original bytes offline."""
    return _read_ms05(_verified_original(item, _MS05))


def _read_ms05(item):
    source, lines = _original(item)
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
        _MS05_PROCESSING,
    )
    return GravDMS05(readings, tuple(flights), tuple(labels))
