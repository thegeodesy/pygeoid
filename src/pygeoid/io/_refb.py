"""Headerless RefB coefficients from the NGS Colorado experiment."""

from hashlib import sha256
from pathlib import Path
from re import compile as compile_pattern

import numpy as np
from thegeodesy.numerics import Harmonics, harmonic_size

from pygeoid.models import GravityModel, ModelSource

from ._catalogue import datasets

_DEGREE = 2190
_NUMBER = compile_pattern(rb"-?0\.[0-9]{12}D[+-][0-9]{2}")


def _coefficients(path):
    size = harmonic_size(_DEGREE)
    cosine, sine = np.empty((2, size))
    digest = sha256()
    with Path(path).open("rb") as stream:
        index = 0
        for n in range(_DEGREE + 1):
            for m in range(n + 1):
                line = stream.readline(128)
                digest.update(line)
                fields = line.split()
                if len(fields) != 4:
                    raise ValueError(f"Invalid or missing RefB record at ({n}, {m})")
                degree, order, c, s = fields
                if (
                    not degree.isdigit()
                    or not order.isdigit()
                    or int(degree) != n
                    or int(order) != m
                ):
                    raise ValueError(f"Expected RefB index ({n}, {m})")
                if not _NUMBER.fullmatch(c) or not _NUMBER.fullmatch(s):
                    raise ValueError(f"Invalid RefB coefficient at ({n}, {m})")
                cosine[index] = float(c.replace(b"D", b"E"))
                sine[index] = float(s.replace(b"D", b"E"))
                index += 1
        if stream.read(1):
            raise ValueError("Extra RefB records")
    if cosine[:3].any() or sine[:3].any():
        raise ValueError("Expected zero RefB degrees zero and one")
    return Harmonics(cosine, sine), digest.hexdigest()


def read_refb(path, *, gm, radius, normalisation, condon_shortley, tide_system, frame):
    """Read the NGS Colorado RefB v050317a coefficients offline.

    Parameters
    ----------
    path : path-like
        Original local file matching catalogue entry `colorado.refb`.
    gm, radius : pint.Quantity
        Assumed positive scalar gravitational parameter (m³/s²) and
        expansion radius (m). The file contains neither constant.
    normalisation : {'4pi'}
        Declare fully normalised dimensionless real coefficients.
    condon_shortley : False
        Declare absence of the Condon–Shortley phase.
    tide_system, frame : str or None
        Permanent tide system and Earth-fixed realisation. Pass None
        explicitly for unknown conventions. No value is inferred from
        the file name or from the ellipsoid used for other observations.

    Returns
    -------
    pygeoid.models.GravityModel
        Coefficients through degree and order 2190. Degrees zero and
        one are stored as supplied zeros. Only degrees 2 to 2190
        contribute. The model alone cannot predict absolute gravity.
        No coefficient error estimates are available in this file.

    Raises
    ------
    ValueError
        For a different edition, inconsistent indexing, unsupported
        conventions or invalid model constants.

    Notes
    -----
    The NOAA National Geodetic Survey Colorado 1 cm Geoid Experiment
    supplies a headerless table of degree, order, cosine and sine
    coefficients. The digest identifies the bytes. The caller is
    responsible for justifying the declared expansion conventions.
    See https://geodesy.noaa.gov/GEOID/research/co-cm-experiment/.
    """
    if (
        not isinstance(normalisation, str)
        or normalisation != "4pi"
        or condon_shortley is not False
    ):
        raise ValueError("Declare 4pi normalisation without Condon–Shortley phase")
    entry = next(
        item
        for item in datasets("colorado")
        if (item.file.id, item.file.edition) == ("colorado.refb", "v050317a")
    )
    verified = entry.verify_local(path)
    coefficients, digest = _coefficients(verified)
    if digest != entry.file.sha256:
        raise ValueError("RefB changed after verification")
    return GravityModel(
        name="RefB v050317a",
        body="Earth",
        gm=gm,
        radius=radius,
        coefficients=coefficients,
        first_degree=2,
        tide_system=tide_system,
        frame=frame,
        source=ModelSource(
            file=Path(entry.file.filename).name,
            sha256=digest,
            notes=(
                "NGS Colorado 1 cm Geoid Experiment, colorado.refb v050317a",
                "Headerless. GM, radius, 4pi normalisation, phase, tide and "
                "frame are caller declarations.",
                "Degrees zero and one supplied as zeros. No monopole added.",
            ),
        ),
    )
