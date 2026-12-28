"""Inspection of the five pinned regional input profiles."""

import math
from pathlib import Path

from thegeodesy.numerics import harmonic_index

from ._refb import _coefficients


def inspect_records(key, path):
    """Read a regional file and return coverage and field controls.

    Parameters
    ----------
    key : str
        Registered regional file identifier. The profile is edition-specific.
    path : path-like
        Verified local original. No network or persistent cache is used.

    Returns
    -------
    dict
        Record count and selected controls in source units. The land and
        flight gravity fields are in mGal. No reduction is applied. The
        GPS benchmark difference uses IGS08 minus NAVD88 heights in metres.
        RefB coefficients are dimensionless and retain source normalisation.

    Raises
    ------
    ValueError
        Unexpected record layout, non-finite value, invalid coordinates,
        timestamp width or coefficient indexing.
    """
    if key == "colorado.refb":
        coeffs, _ = _coefficients(path)
        return dict(
            records=len(coeffs.cosine),
            degree=coeffs.degree,
            c00=float(coeffs.cosine[0]),
            c20=float(coeffs.cosine[harmonic_index(2, 0)]),
            s2190_1099=float(coeffs.sine[harmonic_index(2190, 1099)]),
        )
    controls = {}
    groups = set()
    unknown = 0
    west = math.inf
    count = 0
    with Path(path).open("rb") as stream:
        if key in {"colorado.gpsbm", "colorado.ms05"}:
            header = stream.readline()
            if not header.startswith(
                b"index,latitude,longitude,igs08_geodetic_ht,navd88_orthometric_ht,pid,state,"
                if key == "colorado.gpsbm"
                else (
                    b"block,line,time(YYYYMMDDHHMMSS.SSS),"
                    b"lat(deg),lon(deg),h(m),g (mGal)"
                )
            ):
                raise ValueError("Unexpected regional header")
        for count, line in enumerate(stream, 1):
            if key == "colorado.land":
                lat, lon, height, gravity, survey, year = line.split()
                groups.add(int(survey))
                unknown += int(year) == 9999
                values = [float(height), float(gravity)]
                if count == 1:
                    controls["gravity_mGal"] = values[1]
            elif key == "colorado.ms05":
                block, flight, stamp, lat, lon, height, gravity = line.strip().split(
                    b","
                )
                if block != b"MS05" or len(stamp) != 17 or not stamp.isdigit():
                    raise ValueError("Invalid MS05 timestamp")
                groups.add(flight)
                values = [float(height), float(gravity)]
                if count == 1:
                    controls["gravity_mGal"] = values[1]
            elif key == "colorado.gpsbm":
                index, lat, lon, h_igs, h_navd, pid, state, _ = line.strip().split(
                    b",", 7
                )
                if not pid or not state or int(index) != count:
                    raise ValueError("Invalid benchmark")
                groups.add(pid)
                values = [float(h_igs), float(h_navd)]
                if count == 1:
                    controls["height_difference_m"] = round(values[0] - values[1], 3)
            elif key == "auvergne.gravity":
                if not line.endswith(b"\r\n"):
                    raise ValueError("Unexpected record ending")
                index, lat, lon, h1, h2, h3, g, anomaly = line.split()
                values = list(map(float, (index, h1, h2, h3, g, anomaly)))
                if count == 1:
                    controls["gravity_m_s2"] = float(g)
            else:
                raise ValueError("Unknown regional profile")
            if (
                not all(map(math.isfinite, values))
                or not -90 <= float(lat) <= 90
                or not -180 <= float(lon) <= 360
            ):
                raise ValueError("Invalid regional coordinates or data")
            west = min(west, float(lon))
    if not count:
        raise ValueError("Empty regional file")
    if groups:
        controls["groups"] = len(groups)
    if key == "colorado.land":
        controls["unknown_years"] = unknown
    if key == "auvergne.gravity":
        controls["west_deg"] = west
    return dict(records=count, **controls)
