"""Original gravity observations from the NGS Colorado experiment."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.metrology import Quantity
from thegeodesy.referencing.heights import Height, VerticalReference

from pygeoid.fields import GravitySurvey

from ._catalogue import datasets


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
        if self.readings.height.reference.kind != "orthometric":
            raise ValueError("Expected orthometric land heights")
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
            if (
                not isinstance(survey, str)
                or not survey.isascii()
                or not survey.isdigit()
                or key != f"{survey}/{index}"
            ):
                raise ValueError(f"Invalid survey ID on land row {index}")
            if (
                not isinstance(year, str)
                or not year.isascii()
                or not year.isdigit()
                or len(year) != 4
                or (year != "9999" and not "1000" <= year <= "2021")
            ):
                raise ValueError(f"Invalid year on land row {index}")

    @property
    def years(self):
        """Return integer survey years with None for each unknown year."""
        return tuple(None if code == "9999" else int(code) for code in self.year_codes)


def _original(path, key, edition):
    dataset = next(
        d for d in datasets("colorado") if (d.file.id, d.file.edition) == (key, edition)
    )
    verified = dataset.verify_local(path)
    with verified.open("rb") as stream:
        data = stream.read(dataset.file.size + 1)
    # Bind the parsed snapshot even if another writer replaces the file.
    if sha256(data).hexdigest() != dataset.file.sha256:
        raise ValueError(f"{key} changed after verification")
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
        the survey label with the one-based file row. Uncertainties and
        permanent tide convention remain unknown.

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
    source, lines = _original(path, "colorado.land", "ngs-2021")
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
        VerticalReference("orthometric", "Colorado land MSL (unspecified datum)", None),
        "Column 4 interpreted as observed gravity in mGal despite the "
        "free-air anomaly description in the NGS readme.",
    )
    return ColoradoLand(readings, tuple(surveys), tuple(codes))
