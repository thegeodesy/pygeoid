"""Compare the NGS Colorado gravity inputs with Wang et al. (2021), Table 1.

Run `python examples/colorado_table1.py CACHE --fetch` once with the PyGeoid
fetch extra. Omit `--fetch` to verify an existing cache and run offline.
The JSON report retains unrounded statistics. The exit status is nonzero
if observation counts or the expected discrepancies change.

The latitude-dependent second-order GRS80 series is a reproducible choice
for this comparison. Agreement at printed precision cannot identify the
authors' exact processing or establish a geoid accuracy. Land H is an
explicit approximation. Flight h is ellipsoidal. Use all supplied rows
without further filtering, debiasing, atmospheric or terrain corrections.

https://geodesy.noaa.gov/GEOID/research/co-cm-experiment/
https://doi.org/10.1007/s00190-021-01567-9
"""

import argparse
import json
from pathlib import Path

import numpy as np
from thegeodesy import __version__ as core_version
from thegeodesy.gravity import GRS80

from pygeoid import __version__, u
from pygeoid.io import (
    fetch_datasets,
    read_colorado_land,
    read_gravd_ms05,
    verify_datasets,
)
from pygeoid.reductions import NormalGravityReduction

INPUTS = (("colorado.land", "ngs-2021"), ("colorado.ms05", "median-debiased-1hz"))
COLUMNS = ("mean", "sd", "rms", "minimum", "maximum")
# Wang et al. (2021), Table 1, in column order above.
PUBLISHED = {
    "land": {
        "gravity_mgal": (5.3, 38.2, 38.5, -165.7, 211.9),
        "height_m": (2134, 577, 2201, 950, 4399),
    },
    "flight": {
        "gravity_mgal": (5.7, 29.0, 29.5, -45.6, 123.5),
        "height_m": (6186, 695, 6225, 5209, 7905),
    },
}
COUNTS = {
    "land": {"observations": 59303, "surveys": 137, "unknown_years": 32042},
    "flight": {"observations": 283716, "lines": 56},
}
# The supplied heights disagree with two published entries. Keep both visible.
EXPECTED_HEIGHTS = {
    "land.height_m.mean": {"rounded": 2124, "published": 2134},
    "flight.height_m.maximum": {"rounded": 7906, "published": 7905},
}
EXPECTED_CLOSED = {
    "land.gravity_mgal.maximum": {"rounded": 212.0, "published": 211.9},
    "flight.gravity_mgal.rms": {"rounded": 29.6, "published": 29.5},
    "flight.gravity_mgal.maximum": {"rounded": 123.6, "published": 123.5},
}


def _statistics(values):
    """Compute population SD and uncentred RMS over the entire vector."""
    return {
        "mean": float(np.mean(values)),
        "sd": float(np.std(values, ddof=0)),
        "rms": float(np.sqrt(np.mean(values**2))),
        "minimum": float(np.min(values)),
        "maximum": float(np.max(values)),
    }


def _residuals(survey, comparison, law):
    reduction = NormalGravityReduction(
        survey, field=GRS80, comparison=comparison, law=law
    )
    return reduction.result.values.nominal.m_as(u.mGal)


def _summary(survey, comparison, **counts):
    if any(survey.gravity.mask):
        raise ValueError("The comparison requires every original observation")
    series = _residuals(survey, comparison, "latitude")
    closed = _residuals(survey, comparison, "closed")
    return {
        "original": {
            "id": survey.source.id,
            "edition": survey.source.edition,
            "sha256": survey.source.sha256,
            "processing": survey.processing,
        },
        "counts": {"observations": len(series), **counts},
        "comparison": comparison,
        "height_m": _statistics(survey.height.values.nominal.m_as(u.m)),
        "gravity_mgal": _statistics(series),
        "closed_mgal": _statistics(closed),
        "max_abs_change_mgal": float(np.max(abs(series - closed))),
    }


def _compare(results):
    differences, closed_differences = {}, {}
    for name, published in PUBLISHED.items():
        for quantity, digits in (("gravity_mgal", 1), ("height_m", 0)):
            for key, reference in zip(COLUMNS, published[quantity], strict=True):
                label = f"{name}.{quantity}.{key}"
                value = round(results[name][quantity][key], digits)
                if value != reference:
                    differences[label] = {"rounded": value, "published": reference}
                if quantity == "gravity_mgal":
                    closed = round(results[name]["closed_mgal"][key], digits)
                    if closed != reference:
                        closed_differences[label] = {
                            "rounded": closed,
                            "published": reference,
                        }

    counts = {name: results[name]["counts"] for name in COUNTS}
    matched = (
        counts == COUNTS
        and differences == EXPECTED_HEIGHTS
        and closed_differences == EXPECTED_CLOSED
    )
    return {
        "pygeoid": __version__,
        "thegeodesy": core_version,
        "reference": "Wang et al. (2021), Table 1, doi:10.1007/s00190-021-01567-9",
        "field": "GRS80",
        "law": "latitude",
        "results": results,
        "differences": differences,
        "closed_gravity_differences": closed_differences,
        "matches_expected_comparison": matched,
    }


def compare_table(root):
    """Verify both original files offline and return a JSON-compatible report."""
    ground, airborne = verify_datasets(INPUTS, root=root)
    land = read_colorado_land(ground.path)
    flight = read_gravd_ms05(airborne.path)
    return _compare(
        {
            "land": _summary(
                land.readings,
                "orthometric-proxy",
                surveys=len(set(land.survey_ids)),
                unknown_years=land.years.count(None),
            ),
            "flight": _summary(
                flight.readings, "disturbance", lines=len(set(flight.line_ids))
            ),
        }
    )


def main():
    """Optionally populate the cache, then print the offline comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--fetch", action="store_true", help="Fetch missing inputs")
    args = parser.parse_args()
    if args.fetch:
        fetch_datasets(INPUTS, root=args.cache)
    report = compare_table(args.cache)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["matches_expected_comparison"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
