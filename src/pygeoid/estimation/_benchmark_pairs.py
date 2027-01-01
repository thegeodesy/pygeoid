"""Matched comparison of two explicitly compatible height predictions."""

from collections.abc import Mapping
from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in

from ._height_eligibility import _height_eligibility
from ._height_residuals import _height_residuals


def _benchmark_pairs(
    h,
    height,
    left,
    right,
    *,
    rows,
    training,
    withheld_strata,
    training_complete,
    kind,
    groups,
    valid,
    conventions,
):
    """Predictions are (IDs, values, valid flags, conventions).

    Compare the same explicit frame, epoch, tide system, height type and
    datum. True flags denote retained observations and predictions.
    """
    rows = tuple(rows)
    ids = tuple(r[0] for r in rows)
    if (
        not isinstance(conventions, tuple)
        or len(conventions) != 5
        or not all(isinstance(x, str) and x.strip() for x in conventions)
        or conventions[3]
        != {"orthometric-geoid": "geoid", "normal-quasigeoid": "quasigeoid"}.get(kind)
        or np.ma.is_masked(valid)
        or np.asarray(valid).dtype != bool
        or np.shape(valid) != (len(ids),)
    ):
        raise ValueError("Explicit compatible conventions and validity flags required")
    e, reasons = _height_eligibility(
        rows,
        training=training,
        withheld_strata=withheld_strata,
        training_complete=training_complete,
    )
    values = []
    masks = []
    for labels, prediction, mask, metadata in (left, right):
        labels = tuple(labels)
        if (
            len(set(labels)) != len(labels)
            or set(labels) != set(ids)
            or metadata != conventions
            or np.shape(prediction) != (len(labels),)
        ):
            raise ValueError("Incompatible prediction identity or convention")
        if (
            np.ma.is_masked(mask)
            or np.asarray(mask).dtype != bool
            or np.shape(mask) != (len(labels),)
        ):
            raise ValueError("Invalid prediction mask")
        index = {k: i for i, k in enumerate(labels)}
        i = [index[k] for k in ids]
        values.append(prediction[i])
        masks.append(np.asarray(mask)[i])
    support = np.asarray(valid) & masks[0] & masks[1]
    results = tuple(
        _height_residuals(
            h,
            height,
            v,
            kind=kind,
            groups=groups,
            valid=support,
            independent=e,
            datum_compatible=True,
        )
        for v in values
    )
    return (
        ids,
        e & support,
        reasons,
        tuple(k for k, ok in zip(ids, support, strict=True) if not ok),
        results,
    )


class _PairedDatumDiagnostics(NamedTuple):
    raw: tuple
    shifts: tuple | None
    corrected: tuple | None
    demeaning: tuple | None


class _WithinRegions(NamedTuple):
    residuals: u.Quantity
    groups: dict
    count: int
    rms: u.Quantity | None


def _benchmark_pairs_with_offsets(
    h, height, left, right, *, regional_shifts=None, demean=False, **options
):
    """Retain matched raw scores and optionally apply externally supplied shifts.

    regional_shifts is a pair of region-to-length mappings, left and
    right. Each shift is added to the corresponding prediction, so it
    is subtracted from h-height-prediction. All declared regions require
    explicit shifts (including zero). None requests no correction.
    Demeaning is a separate descriptive diagnostic of the raw residuals,
    not an estimated datum correction. Empty and singleton regions have
    no centred diagnostic and are excluded from its pooled RMS.
    """
    if type(demean) is not bool:
        raise ValueError("Explicit demeaning choice required")
    raw = _benchmark_pairs(h, height, left, right, **options)
    ids, eligible, _, _, results = raw
    groups = np.asarray(options["groups"], dtype=object)
    names = set(groups)
    corrected = shifts = diagnostics = None

    if regional_shifts is not None:
        if (
            not isinstance(regional_shifts, (tuple, list))
            or len(regional_shifts) != 2
            or any(
                not isinstance(m, Mapping) or set(m) != names for m in regional_shifts
            )
        ):
            raise ValueError(
                "Expected explicit shifts for both predictions and all regions"
            )
        shifts = []
        corrected = []
        for mapping, result in zip(regional_shifts, results, strict=True):
            converted = {}
            for name, quantity in mapping.items():
                value = magnitude_in(quantity, u.m)
                if (
                    np.ma.is_masked(value)
                    or np.ndim(value)
                    or np.asarray(value).dtype.kind not in "fiu"
                    or not np.isfinite(value)
                ):
                    raise ValueError("Expected finite scalar regional shift")
                converted[name] = float(value)
            shifts.append({name: value * u.m for name, value in converted.items()})
            prediction_shift = np.array([converted[g] for g in groups]) * u.m
            corrected.append(
                _height_residuals(
                    result[0],
                    np.zeros(len(ids)) * u.m,
                    prediction_shift,
                    kind=options["kind"],
                    groups=groups,
                    valid=eligible,
                    independent=eligible,
                    datum_compatible=True,
                )
            )
        shifts, corrected = tuple(shifts), tuple(corrected)

    if demean:
        diagnostics = []
        for residuals, regional, _, _ in results:
            r = residuals.m_as(u.m)
            values = np.full(len(ids), np.nan)
            report = {}
            for name, stats in regional.items():
                use = eligible & (groups == name)
                count = stats["count"]
                status = (
                    "empty"
                    if count == 0
                    else "singleton"
                    if count == 1
                    else "available"
                )
                if count >= 2:
                    values[use] = r[use] - stats["mean"].m_as(u.m)
                report[name] = dict(
                    count=count,
                    status=status,
                    rms=stats["centred_rms"] if count >= 2 else None,
                )
            use = np.isfinite(values)
            rms = np.sqrt(np.mean(values[use] ** 2)) * u.m if use.any() else None
            diagnostics.append(
                _WithinRegions(values * u.m, report, int(use.sum()), rms)
            )
        diagnostics = tuple(diagnostics)
    return _PairedDatumDiagnostics(raw, shifts, corrected, diagnostics)
