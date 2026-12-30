"""Inspection of the five pinned regional input profiles."""

import math
from pathlib import Path

from thegeodesy.numerics import harmonic_index

from ._colorado import _MS05_HEADER, GravDMS05, _check_land_metadata, _ms05_id
from ._refb import _coefficients


def _inspect_colorado_gravity(key, stream):
    land = key == "colorado.land"
    if not land and stream.readline().rstrip() != _MS05_HEADER:
        raise ValueError("Unexpected MS05 header")

    groups = set()
    seen_ids = set()
    unknown = 0
    count = 0
    west, east = math.inf, -math.inf
    for count, text in enumerate(stream, 1):
        row = count if land else count + 1
        try:
            if land:
                lat, lon, height, gravity, group, year = text.split()
            else:
                block, group, stamp, lat, lon, height, gravity = text.split(",")
                if block != GravDMS05.block:
                    raise ValueError("Invalid MS05 block")
                observation_id = _ms05_id(group, stamp)
                if observation_id in seen_ids:
                    raise ValueError(f"Duplicate MS05 observation ID {observation_id}")
                seen_ids.add(observation_id)
            lat, lon, height, gravity = map(float, (lat, lon, height, gravity))
        except ValueError as exc:
            raise ValueError(f"Invalid {key} row {row} ({exc})") from exc

        if land:
            _check_land_metadata(group, year, row)
            unknown += year == "9999"
        groups.add(group)

        if not -90 <= lat <= 90 or not -180 <= lon < 360:
            raise ValueError(f"Invalid coordinates on {key} row {row}")
        west, east = min(west, lon), max(east, lon)
        if west < 0 and east > 180:
            raise ValueError(f"Mixed longitude conventions on {key} row {row}")
        if not math.isfinite(height) or not math.isfinite(gravity) or gravity <= 0:
            raise ValueError(f"Invalid height or gravity on {key} row {row}")
        if count == 1:
            first_gravity = gravity

    if not count:
        raise ValueError("Empty regional file")
    controls = dict(records=count, gravity_mGal=first_gravity, groups=len(groups))
    if land:
        controls["unknown_years"] = unknown
    return controls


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
        Record count and selected controls in source units. For Colorado
        land and MS05, ``gravity_mGal`` is the first reading without reduction.
        ``groups`` counts distinct land survey or flight line labels, including
        leading zeros. Land ``unknown_years`` counts rows coded 9999. The
        GPS benchmark difference uses IGS08 minus NAVD88 heights in metres.
        RefB coefficients are dimensionless and retain source normalisation.

    Raises
    ------
    ValueError
        Unexpected record layout, non-finite value, invalid coordinates
        or coefficient indexing. Colorado gravity records require positive
        gravity and a single longitude convention. Land survey IDs must be
        digits and years must be 1000 to 2021 or 9999. MS05 requires a
        line label of digits and a valid 17-digit civil date and time
        with hours from 00 to 23.
        Repeating a time label on the same line raises an error.

    Notes
    -----
    Colorado land and MS05 records may end in LF, CRLF or CR.
    MS05 inspection retains each exact line and time pair to detect
    duplicates. Different lines may share a time. No time scale is
    inferred and gaps are left intact.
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
    if key in {"colorado.land", "colorado.ms05"}:
        with Path(path).open(encoding="ascii", newline=None) as stream:
            return _inspect_colorado_gravity(key, stream)

    controls = {}
    groups = set()
    west = math.inf
    count = 0
    with Path(path).open("rb") as stream:
        if key == "colorado.gpsbm":
            if not stream.readline().startswith(
                b"index,latitude,longitude,igs08_geodetic_ht,navd88_orthometric_ht,pid,state,"
            ):
                raise ValueError("Unexpected regional header")
        for count, line in enumerate(stream, 1):
            if key == "colorado.gpsbm":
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
    if key == "auvergne.gravity":
        controls["west_deg"] = west
    return dict(records=count, **controls)
