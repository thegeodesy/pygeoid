"""Read reduced gravity from independent, data-only scientific records."""

from collections.abc import Mapping, Set
from math import fsum, isfinite
from os import PathLike

import numpy as np
from scipy.sparse import csr_matrix
from thegeodesy import u
from thegeodesy.conventions import tide_system as normalise
from thegeodesy.data import ObservationVector
from thegeodesy.data.records import load_record, scientific_record
from thegeodesy.fields import FieldSites
from thegeodesy.metrology import Quantity, SourceRegistry
from thegeodesy.referencing import Epoch
from thegeodesy.referencing.stations import HeightAboveMark, StationHistory

from pygeoid.models import GravityObservations, GravityRow


def _label(key):
    if not isinstance(key, str) or not key or key.strip() != key:
        raise ValueError("Invalid gravity identifier")
    return key


def _time(t):
    if not isinstance(t, Epoch) or t.shape or t.scale != "utc":
        raise ValueError("Expected a scalar UTC epoch")
    return t


def _interval(start, epoch, end):
    _time(epoch)
    if (
        int((epoch - _time(start)).nanoseconds) < 0
        or int((_time(end) - epoch).nanoseconds) < 0
    ):
        raise ValueError("Representative epoch outside observation interval")


def _site(sample, marks):
    history = sample["history"]
    offset = sample["offset"]
    if not isinstance(history, StationHistory) or not isinstance(
        offset, HeightAboveMark
    ):
        raise ValueError("Expected a station history and height above a mark")
    origin = history.at(_time(sample["epoch"]))
    key = tuple(_label(sample[k]) for k in ("station", "point", "height_datum"))
    signature = scientific_record(history)["sha256"]
    if marks.setdefault(key, origin.id) != origin.id or marks.setdefault(
        origin.id, (key, signature)
    ) != (key, signature):
        raise ValueError("Conflicting mark or station history")
    return offset.locate(origin, point=f"{origin.id}/report")


def _claim(seen, identity):
    if identity in seen:
        raise ValueError("Reused acquisition, observation or source row")
    seen.add(identity)


def _occupations(data, seen):
    evidence = data["evidence"]
    if set(data["parents"].ids) != set(evidence) or set(evidence) != set(
        data["samples"]
    ):
        raise ValueError("Inconsistent occupation ancestry")
    for key, entry in evidence.items():
        _claim(seen, ("acquisition", _label(entry["acquisition_id"])))
        _label(entry["instrument"])
        _label(entry["reference"])
        ids = entry["observation_ids"]
        if not isinstance(ids, tuple):
            raise ValueError("Missing occupation observation inventory")
        for obs in ids:
            _claim(seen, ("observation", _label(obs)))
        sample = data["samples"][key]
        start, end = _time(entry["start"]), _time(entry["end"])
        _interval(start, sample["epoch"], end)
        if not any(
            int((start - seg.start).nanoseconds) >= 0
            and int((end - seg.end).nanoseconds) < 0
            for seg in sample["history"].segments
        ):
            raise ValueError("Occupation spans a station break")
        if entry["drops"] is not None:
            drops = entry["drops"]
            if (
                not ids
                or len(drops) != len(ids)
                or {d["id"] for d in drops} != set(ids)
            ):
                raise ValueError("Inconsistent drop inventory")
            for drop in drops:
                _interval(start, drop["epoch"], end)
                w = drop["weight"]
                if (
                    type(drop["accepted"]) is not bool
                    or type(w) not in (int, float)
                    or not isfinite(w)
                    or w < 0
                    or (not drop["accepted"] and w != 0)
                ):
                    raise ValueError("Invalid drop decision or weight")
            if abs(fsum(d["weight"] for d in drops) - 1) > 1e-12:
                raise ValueError("Drop weights must sum to one")
    return {
        key: tuple(evidence[k]["acquisition_id"] for k in row["samples"])
        for key, row in data["rows"].items()
    }


def _network(data, seen):
    evidence = data["evidence"]
    active = set()
    for key, reading in evidence.items():
        _claim(seen, ("observation", _label(key)))
        source, line = reading["source"]
        _claim(seen, ("source", _label(source), line))
        if type(reading["accepted"]) is not bool:
            raise ValueError("Missing reading decision")
        if reading["accepted"]:
            active.add(key)
    parents = data["parents"].ids
    if active != set(parents):
        raise ValueError("Expected exactly the accepted network readings")
    times = [_time(evidence[key]["epoch"]) for key in parents]
    first = next(iter(data["samples"].values()))
    epoch = _time(first["epoch"])
    _interval(min(times), epoch, max(times))
    for sample in data["samples"].values():
        if int((_time(sample["epoch"]) - epoch).nanoseconds) != 0:
            raise ValueError("Use a single network reporting epoch")
        delta = sample["offset"].height - first["offset"].height
        if (
            sample["height_datum"] != first["height_datum"]
            or delta.nominal.magnitude != 0
            or delta.uncertainty.missing
            or delta.uncertainty.std.magnitude != 0
        ):
            raise ValueError("Inconsistent network reporting height or datum")
    if any(row["kind"] != "difference" for row in data["rows"].values()):
        raise ValueError("A relative network supplies only differences")
    return dict.fromkeys(data["rows"], parents)


def _network_operator(data, g):
    parents = data["parents"]
    reduction = data["reduction"]
    matrix = reduction["coefficients"]
    centres = reduction["centres_ugal"]
    # Check the stored numbers before conversion can hide strings or booleans.
    if any(type(v) not in (int, float) for row in matrix for v in row) or any(
        type(v) not in (int, float) for v in centres
    ):
        raise ValueError("Expected bare real network coefficients and centres")
    matrix = np.asarray(matrix, dtype=float)
    centres = np.asarray(centres, dtype=float)
    if (
        matrix.shape != (len(data["observations"].ids), len(g))
        or centres.shape != g.shape
        or not np.isfinite(matrix).all()
        or not np.isfinite(centres).all()
    ):
        raise ValueError("Invalid network reduction dimensions or coefficients")
    # Numerical offsets represent instrument zeros. One offset per
    # uninterrupted state must vanish from every physical contrast.
    states = {}
    for j, key in enumerate(parents.ids):
        state = data["evidence"][key]["state"]
        if not isinstance(state, tuple) or len(state) != 3:
            raise ValueError("Missing meter state")
        states.setdefault(tuple(map(_label, state)), []).append(j)
    for cols in states.values():
        if not np.all(centres[cols] == centres[cols[0]]) or not np.allclose(
            matrix[:, cols].sum(axis=1), 0, atol=1e-10, rtol=0
        ):
            raise ValueError("Network difference depends on an instrument zero")
    g = g - centres
    # A unit change at a point must map to the signed incidence column,
    # including the datum point, whose fitted gravity parameter is fixed.
    points = [_label(data["evidence"][k]["point"]) for k in parents.ids]
    for point in set(points) | set(data["samples"]):
        cols = np.array([p == point for p in points])
        actual = matrix[:, cols].sum(axis=1)
        expected = []
        for k in data["observations"].ids:
            a, b = data["rows"][k]["samples"]
            expected.append(int(b == point) - int(a == point))
        if not np.allclose(actual, expected, rtol=0, atol=1e-10):
            raise ValueError("Network coefficients disagree with tie direction")
    return csr_matrix(matrix), g


def _endpoints(data):
    """Map fitted parameters to directed ties, holding the datum fixed."""
    info = data["reduction"]
    beta = info["parameters"].to(u.uGal)
    labels = info["labels"]
    if beta.nominal.shape != (len(labels),):
        raise ValueError("Expected one label per fitted parameter")
    cols = {key: i for i, (kind, key) in enumerate(labels) if kind == "gravity"}
    datum = _label(info["datum"])
    points = {data["evidence"][k]["point"] for k in data["parents"].ids}
    if (
        datum not in points
        or len(cols) != sum(kind == "gravity" for kind, _ in labels)
        or set(cols) != points - {datum}
    ):
        raise ValueError("Inconsistent network gravity parameters or datum")
    incidence = np.zeros((len(data["rows"]), len(labels)))
    for i, key in enumerate(data["observations"].ids):
        a, b = data["rows"][key]["samples"]
        if a != datum:
            incidence[i, cols[a]] = -1
        if b != datum:
            incidence[i, cols[b]] = 1
    return csr_matrix(incidence), beta


def _check_map(data, operator):
    """Confirm values and signed responses, including shared unknown errors."""
    original = data["parents"].values
    values = original.to(u.uGal)
    result = data["observations"].values.to(u.uGal)
    g = values.nominal.magnitude
    if data["reduction"]["kind"] == "network":
        operator, g = _network_operator(data, g)
        incidence, beta = _endpoints(data)
        _linear_check(incidence, beta.nominal.magnitude, beta, result)
        conversion = 0
        if original.nominal.units != u.uGal:
            # Both unit scalings and their factors round at the scale of
            # the full reading, before removing the instrument zero.
            conversion = (
                4
                * np.finfo(float).eps
                * (abs(operator) @ abs(values.nominal.magnitude))
            )
        _linear_check(operator, g, values, result, incidence, beta, conversion)
    else:
        _linear_check(operator, g, values, result)


def _linear_check(operator, g, values, result, incidence=None, beta=None, conversion=0):
    # Account for rounding in the individual fitted endpoints before
    # differencing. Their responses can be large even when the combined
    # reading coefficient cancels to nearly zero.
    eps = 32 * np.finfo(float).eps * max(1, operator.shape[1])
    scale = abs(operator) @ np.abs(g) + np.abs(result.nominal.magnitude)
    extra = {}
    if incidence is not None:
        scale += abs(incidence) @ abs(beta.nominal.magnitude)
        extra = beta.responses
    if not np.all(
        np.abs(operator @ g - result.nominal.magnitude) <= eps * scale + conversion
    ):
        raise ValueError("Gravity disagrees with its reduction")
    inputs = values.responses
    outputs = result.responses
    for source in inputs.keys() | outputs.keys():
        if source not in inputs:
            raise ValueError("Unexplained uncertainty source")
        predicted = operator @ inputs[source]
        difference = predicted - outputs[source] if source in outputs else predicted
        envelope = abs(operator) @ abs(inputs[source])
        if source in extra:
            envelope = envelope + abs(incidence) @ abs(extra[source])
        if (abs(difference) - eps * envelope).max() > 0:
            raise ValueError("Inconsistent signed uncertainty response")


def _read(data, seen, marks, tide, basis):
    required = {
        "schema": "gravity-observations/1",
        "observable": "gravity-magnitude",
        "direction": "downward",
        "centrifugal": "included",
        "correction_sign": "additive",
        "correction_basis": basis,
    }
    if (
        any(
            not isinstance(data.get(k), str) or data[k] != v
            for k, v in required.items()
        )
        or normalise(data["tide_system"]) != tide
    ):
        raise ValueError(
            "Incompatible gravity schema, observable, direction or conventions"
        )
    obs, parents = data["observations"], data["parents"]
    if not all(
        isinstance(v, ObservationVector) and not any(v.mask) for v in (obs, parents)
    ) or set(data["rows"]) != set(obs.ids):
        raise ValueError("Missing or masked gravity rows")
    kind = data["reduction"]["kind"]
    samples = data["samples"]
    if not samples or kind not in ("occupations", "network"):
        raise ValueError("Missing samples or unsupported reduction")

    # Scope local point labels to one file by its first unique output ID.
    prefix = f"{len(obs.ids[0])}:{obs.ids[0]}:"
    ancestry = (
        _occupations(data, seen) if kind == "occupations" else _network(data, seen)
    )
    rows = {}
    for key in obs.ids:
        row = data["rows"][key]
        if not isinstance(row["samples"], tuple):
            raise ValueError("Expected ordered samples")
        keys = tuple(prefix + _label(k) for k in row["samples"])
        rows[key] = GravityRow(row["kind"], keys, row["weights"], ancestry[key])

    # Storage may sort mapping keys. Network parent IDs identify readings,
    # so take distinct endpoints in the directed observation sequence.
    order = parents.ids
    if kind == "network":
        order = tuple(
            dict.fromkeys(k for key in obs.ids for k in data["rows"][key]["samples"])
        )
    if set(order) != set(samples):
        raise ValueError("Missing or unused gravity samples")
    sites = {prefix + _label(k): _site(samples[k], marks) for k in order}
    block = GravityObservations(
        FieldSites(sites), obs, rows, tide, basis, observable=data["observable"]
    )
    _check_map(data, block.operator.matrix)
    return block


def read_gravity(paths, *, tide_system, correction_basis):
    """Read and check dated gravity observations without applying corrections.

    Parameters
    ----------
    paths : path-like or ordered iterable of path-like
        Local gravity-observations/1 files saved with
        `thegeodesy.data.records.save_record`. File and observation order
        determine the result order. Supply each acquisition once. Several
        reductions of common parents must be in the same record.
        Require explicit downward gravity magnitude including centrifugal
        acceleration and additive correction signs. Files missing these
        declarations must be exported again with known conventions.
    tide_system : {'zero-tide', 'mean-tide', 'tide-free'}
        Required permanent tide convention.
    correction_basis : str
        Expected identifier for reductions already applied by the producer.
        Verify physical comparability independently before combining surveys.

    Returns
    -------
    GravityObservations
        Downward values in µGal, dated positions and signed operators.
        Each file has its own evaluation IDs. Sites follow occupation
        parent order or the first occurrence of each network endpoint
        in observation order, start before end. Shared source definitions
        are checked across files. No correction, frame transformation,
        gravity datum or height direction is inferred. The observable
        remains gravity magnitude throughout.

    Raises
    ------
    ValueError
        For invalid records, incompatible geometry or conventions, reused
        evidence, or discrepancies in the reported linear reduction.
    OSError
        If a local file cannot be read.

    Notes
    -----
    The checks concern the declared parents and linear reduction. They do
    not refit trajectories or repeat a network adjustment. An absent
    correction history cannot establish whether a correction was applied.
    """
    if isinstance(paths, str | PathLike):
        paths = (paths,)
    if isinstance(paths, Set | Mapping):
        raise TypeError("Supply an ordered collection of paths")
    sources = SourceRegistry()
    seen, marks, points, rows, values = set(), {}, {}, {}, []
    tide, basis = normalise(tide_system), _label(correction_basis)
    for path in paths:
        data = load_record(path, sources=sources)
        try:
            block = _read(data, seen, marks, tide, basis)
        except (KeyError, TypeError, AttributeError, IndexError, OverflowError) as exc:
            raise ValueError("Invalid gravity record") from exc
        if rows.keys() & block.rows.keys():
            raise ValueError("Duplicate gravity observation ID")
        points.update(block.sites.points)
        rows.update(block.rows)
        q = block.observations.values
        values.extend(q[i] for i in range(len(block.rows)))

    if not rows:
        raise ValueError("Supply at least one gravity record")
    obs = ObservationVector(tuple(rows), Quantity.stack(values))
    return GravityObservations(
        FieldSites(points), obs, rows, tide, basis, observable="gravity-magnitude"
    )
