"""Reconstruct reporting sites from dated reference marks and measured ties."""

from dataclasses import replace
from math import isclose

import numpy as np
from thegeodesy import u
from thegeodesy.data.records import scientific_record
from thegeodesy.referencing import Epoch
from thegeodesy.referencing.stations import HeightAboveMark, LocalTie, StationHistory


def _label(key):
    if not isinstance(key, str) or not key or key.strip() != key:
        raise ValueError("Invalid gravity identifier")
    return key


def _time(t):
    if not isinstance(t, Epoch) or t.shape or t.scale != "utc":
        raise ValueError("Expected a scalar UTC epoch")
    return t


def _labels(record):
    return tuple(_label(record[k]) for k in ("station", "point", "height_datum"))


def _solution(mark):
    history, ties = mark["history"], mark["ties"]
    if not isinstance(history, StationHistory) or not isinstance(ties, tuple):
        raise ValueError("Expected a station history and ordered local ties")
    _time(history.segments[0].start)
    if not ties:
        return history

    segments = []
    for segment, tie in zip(history.segments, ties, strict=True):
        if not isinstance(tie, LocalTie):
            raise ValueError("Expected a Cartesian tie for each station segment")
        # Validate target minus reference at the measurement epoch. Carry
        # the displacement back to the coordinate epoch so the velocity
        # acts only once when the target is propagated to the reading.
        target = tie.apply(segment.at(tie.epoch))
        p = segment.site.position
        site = replace(target, position=replace(p, xyz=p.xyz + tie.delta))
        segments.append(replace(segment, site=site))
    return StationHistory(segments)


def _bind(registry, key, value):
    if registry.setdefault(key, value) != value:
        raise ValueError("Conflicting mark, local tie or station history")


def _solutions(marks, registry):
    solutions = {}
    for key, mark in marks.items():
        solution = _solution(mark)
        solutions[_label(key)] = solution
        for history in (mark["history"], solution) if mark["ties"] else (solution,):
            site = history.segments[0].site
            p = site.position
            _bind(registry, "geometry", (p.frame, p.ellipsoid))
            _bind(registry, ("history", site.id), scientific_record(history)["sha256"])
        target = solution.segments[0].site.id
        _bind(registry, ("labels", _labels(mark)), target)
        _bind(registry, ("mark", target), scientific_record(mark)["sha256"])
    return solutions


def _locate(origin, offset, label):
    if not isinstance(offset, HeightAboveMark):
        raise ValueError("Expected a height above the physical mark")
    return offset.locate(origin, point=f"{origin.id}/{label}")


def _check_height(offset, height):
    # Only nominal unit conversion can introduce rounding. Uncertainty
    # responses must cancel exactly, including shared unknown sources.
    delta = (offset.height - height).uncertainty
    if (
        not isclose(
            float(offset.height.nominal.m_as(u.m)),
            float(height.nominal.m_as(u.m)),
            rel_tol=4 * np.finfo(float).eps,
        )
        or delta.missing
        or delta.std.magnitude != 0
    ):
        raise ValueError("Inconsistent network reporting height")


def _check_network(data, solutions):
    first = next(iter(data["samples"].values()))
    epoch = first["epoch"]
    level = first["offset"].height
    marks = data["marks"]
    readings = data["evidence"].values()
    if (
        set(marks) != {r["point"] for r in readings}
        or len({h.segments[0].site.id for h in solutions.values()}) != len(marks)
        or any(m["height_datum"] != first["height_datum"] for m in marks.values())
    ):
        raise ValueError("Inconsistent network marks or datum")
    for sample in data["samples"].values():
        _check_height(sample["offset"], level)

    # Rejected observations and points absent from the requested contrasts
    # still belong to the physical survey.
    installations = {}
    for reading in readings:
        key = reading["point"]
        state = reading["state"]
        if not isinstance(state, tuple) or len(state) != 3:
            raise ValueError("Missing meter state")
        setup = reading["installation"]
        if (
            not isinstance(setup, tuple)
            or len(setup) != 4
            or type(setup[3]) is not int
            or setup[:2] != state[:2]
            or installations.setdefault(setup, key) != key
        ):
            raise ValueError("Inconsistent network installation")
        for name in (*state, setup[2]):
            _label(name)
        t = _time(reading["epoch"])
        for segment in solutions[key].segments:
            if (
                int((epoch - segment.start).nanoseconds) >= 0
                and int((epoch - segment.end).nanoseconds) < 0
            ):
                break
        else:
            raise ValueError("Missing station segment at the reporting epoch")
        origin = segment.at(t)
        if segment.reference != reading["solution"]:
            raise ValueError("Inconsistent reading solution")
        _check_height(reading["report_offset"], level)
        for label in ("sensor", "report"):
            site = _locate(origin, reading[label + "_offset"], label)
            if scientific_record(site) != scientific_record(reading[label]):
                raise ValueError(f"Inconsistent {label} position")


def _reporting_sites(data, order, registry):
    marks = data["marks"]
    solutions = _solutions(marks, registry)
    occupations = data["reduction"]["kind"] == "occupations"
    if occupations and set(marks) != set(order):
        raise ValueError("Inconsistent occupation marks")

    sites = {}
    for key in order:
        sample = data["samples"][key]
        history = solutions[key]
        if _labels(sample) != _labels(marks[key]) or scientific_record(
            history
        ) != scientific_record(sample["history"]):
            raise ValueError("Inconsistent reporting mark or station history")
        origin = history.at(_time(sample["epoch"]))
        sites[key] = _locate(origin, sample["offset"], "report")
        if occupations and scientific_record(sites[key]) != scientific_record(
            data["evidence"][key]["report"]
        ):
            raise ValueError("Inconsistent occupation reporting position")

    if not occupations:
        _check_network(data, solutions)
    return sites
