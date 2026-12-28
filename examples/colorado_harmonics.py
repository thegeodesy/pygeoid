"""Evaluate two gravitational series at three Colorado flight positions.

Run `python examples/colorado_harmonics.py CACHE --fetch` with the fetch extra
once. Omit `--fetch` to repeat the calculation offline. The first, middle and
last GRAV-D MS05 records supply nominal coordinates only. Use the GRS80
ellipsoid for their geodetic to geocentric conversion.

EGM96 supplies GM, radius and tide convention. For headerless RefB this
numerical example assumes GRS80 GM and radius, fully normalised coefficients
and no Condon–Shortley phase. These choices are test inputs. RefB has
no monopole. Report each series separately, without rotation, frame
transformation, permanent tide conversion or subtraction from observations.
Agreement tests numerical synthesis only.

https://geodesy.noaa.gov/GEOID/research/co-cm-experiment/
https://icgem.gfz.de/tom_longtime
"""

import argparse
import json
from pathlib import Path

import erfa
import numpy as np
from thegeodesy import __version__ as core_version
from thegeodesy.gravity import GRS80

from pygeoid import __version__, u
from pygeoid.fields import evaluate_model
from pygeoid.io import (
    fetch_datasets,
    read_gravd_ms05,
    read_icgem,
    read_refb,
    verify_datasets,
)

INPUTS = (
    ("colorado.ms05", "median-debiased-1hz"),
    ("icgem.egm96", "icgem-1996"),
    ("colorado.refb", "v050317a"),
)


def _coordinates(survey, indices):
    lon = survey.longitude.nominal.m_as(u.rad)[indices]
    lat = survey.latitude.nominal.m_as(u.rad)[indices]
    height = survey.height.values.nominal.m_as(u.m)[indices]
    x, y, z = erfa.gd2gce(
        GRS80.a.m_as(u.m), GRS80.surface.flattening, lon, lat, height
    ).T
    rho = np.hypot(x, y)
    return np.arctan2(z, rho) * u.rad, lon * u.rad, np.hypot(rho, z) * u.m


def _series(model, sites):
    result = evaluate_model(model, *sites).harmonics
    return {
        "model": model.name,
        "sha256": model.source.sha256,
        "assumptions": model.source.notes,
        "degrees": [model.first_degree, model.degree],
        "gm_m3_s2": float(model.gm.m_as(u.m**3 / u.s**2)),
        "radius_m": float(model.radius.m_as(u.m)),
        "tide_system": model.tide_system,
        "frame": model.frame,
        "potential_m2_s2": result.field.potential.m_as(u.m**2 / u.s**2).tolist(),
        "inward_m_s2": (-result.field.outward).m_as(u.m / u.s**2).tolist(),
    }


def evaluate_flight_sites(root):
    """Verify cached originals and return a JSON-compatible numerical comparison.

    Parameters
    ----------
    root : path-like
        Existing catalogue root for MS05, EGM96 and RefB.

    Returns
    -------
    dict
        Ordered sample IDs and separate potentials in m²/s² and inward
        radial accelerations in m/s². Positive values point towards the
        centre. The RefB entries contain degrees two and higher only.
    """
    ms05, egm, ref = verify_datasets(INPUTS, root=root)
    survey = read_gravd_ms05(ms05.path).readings
    n = len(survey.gravity.ids)
    indices = [0, n // 2, n - 1]
    sites = _coordinates(survey, indices)
    egm96 = read_icgem(egm.path, zero_degrees=(1,))
    refb = read_refb(
        ref.path,
        gm=GRS80.gm,
        radius=GRS80.a,
        normalisation="4pi",
        condon_shortley=False,
        tide_system=None,
        frame=None,
    )
    return {
        "pygeoid": __version__,
        "thegeodesy": core_version,
        "ms05_sha256": ms05.dataset.file.sha256,
        "sites": [survey.gravity.ids[i] for i in indices],
        "ellipsoid": "GRS80",
        "centrifugal": "excluded",
        "egm96": _series(egm96, sites),
        "refb_scale": "GRS80 GM and radius assumed for numerical testing",
        "refb": _series(refb, sites),
    }


def main():
    """Fetch only on request and print the offline results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--fetch", action="store_true", help="Fetch missing inputs")
    args = parser.parse_args()
    if args.fetch:
        fetch_datasets(INPUTS, root=args.cache)
    print(json.dumps(evaluate_flight_sites(args.cache), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
