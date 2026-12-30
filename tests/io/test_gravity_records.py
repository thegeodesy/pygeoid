"""Check the exchange contract using only the shared scientific types."""

import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.data.records import load_record, save_record
from thegeodesy.geometry import Ellipsoid, GeodesicPath, Position, Site
from thegeodesy.metrology import Quantity, propagate
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch, Interval
from thegeodesy.referencing.stations import (
    HeightAboveMark,
    LocalTie,
    StationHistory,
    StationSegment,
)

from pygeoid.estimation import fit_two_mode_gravity
from pygeoid.io import read_gravity
from pygeoid.models import GravityModel, GravityRow, compare_gravity, gravity_profile


def read(paths):
    return read_gravity(paths, tide_system="zero tide", correction_basis="static")


def sample(k, frame="F", x=6370999, start="2025-01-01"):
    t = Epoch.from_iso(start, scale="utc")
    surface = Ellipsoid("sphere", "Earth", 6371 * u.km, 0)
    p = Position([x, 0, 0] * u.m, surface, frame, t)
    mark = Site(k + "-bolt", p)
    solution = StationSegment(
        mark, [0, 0, 0] * u.m / u.year, t, t + Interval(86400 * 10**9), "test"
    )
    return dict(
        station=k,
        point="bolt",
        height_datum="mark",
        history=StationHistory([solution]),
        epoch=t,
        offset=HeightAboveMark(mark.id, 1 * u.m),
    )


def mark(point):
    return {
        name: point[name] for name in ("station", "point", "height_datum", "history")
    } | dict(ties=())


def locate(point, label="report", offset=None):
    origin = point["history"].at(point["epoch"])
    return (offset or point["offset"]).locate(origin, point=f"{origin.id}/{label}")


def reading(point, line):
    sensor = HeightAboveMark(point["offset"].mark, 30 * u.cm)
    return dict(
        point=point["station"],
        source=("file", line),
        state=("relative", "01", "same"),
        installation=("relative", "01", "loop", line),
        accepted=True,
        epoch=point["epoch"],
        solution="test",
        sensor_offset=sensor,
        report_offset=point["offset"],
        sensor=locate(point, "sensor", sensor),
        report=locate(point),
    )


def absolute(key, q, **kwargs):
    point = sample(key, **kwargs)
    obs = ObservationVector([key], Quantity.stack([q]))
    return dict(
        schema="gravity-observations/1",
        observable="gravity-magnitude",
        direction="downward",
        centrifugal="included",
        correction_sign="additive",
        tide_system="zero-tide",
        correction_basis="static",
        samples={key: point},
        marks={key: mark(point)},
        observations=obs,
        parents=obs,
        evidence={
            key: dict(
                report=locate(point),
                acquisition_id="acq" + key,
                observation_ids=("drop" + key,),
                reference="test",
                instrument="meter",
                start=point["epoch"],
                end=point["epoch"],
                drops=None,
            )
        },
        rows={key: dict(kind="absolute", samples=(key,), weights=(1.0,))},
        reduction=dict(kind="occupations"),
    )


def test_read_many_and_cross_covariance(tmp_path):
    zero = Quantity(0 * u.uGal, uncertainty=2)
    for k, g in zip("AB", [10, 13], strict=True):
        data = absolute(k, zero + Quantity(g * u.uGal, uncertainty=1))
        save_record(tmp_path / k, data)

    group = read([tmp_path / "B", tmp_path / "A"])
    q = group.observations.values
    assert group.observations.ids == ("B", "A")
    assert group.observable == "gravity-magnitude"
    assert group.rows["B"].parents == ("acqB",)
    assert [point.id for point in group.sites.points.values()] == [
        "B-bolt/report",
        "A-bolt/report",
    ]
    assert_allclose(group.sites.radii.nominal.m_as(u.m), 6371000, rtol=0, atol=1e-9)
    assert_allclose(q.nominal.m_as(u.uGal), [13, 10])
    assert_allclose(q.covariance(q).m_as(u.uGal**2), [[5, 4], [4, 5]])
    with pytest.raises(ValueError, match="Reused"):
        read([tmp_path / "A"] * 2)


def reduced():
    q = Quantity([5, 11] * u.uGal, uncertainty=[1, 2]) + Quantity(
        0 * u.uGal, uncertainty=3
    )
    a, b = absolute("A", q[0]), absolute("B", q[1])
    for key in ("samples", "evidence", "marks"):
        a[key].update(b[key])
    a["parents"] = ObservationVector(["A", "B"], q)
    a["rows"] = dict(
        line=dict(kind="difference", samples=("A", "B"), weights=(-1, 1)),
        level=dict(kind="mean", samples=("B", "A"), weights=(0.75, 0.25)),
    )
    values = Quantity.stack([q[1] - q[0], 0.25 * q[0] + 0.75 * q[1]])
    a["observations"] = ObservationVector(["line", "level"], values)
    return a


def test_fixed_operator_and_model_sources(tmp_path):
    save_record(tmp_path / "rows", reduced())
    data = read(tmp_path / "rows")
    assert_allclose(data.operator.matrix.toarray(), [[-1, 1], [0.25, 0.75]])
    zero = Quantity(0 * u.uGal)
    model = ObservationVector(
        data.sites.ids, Quantity.exact([0.003, 0.007] * u.mGal) + zero
    )

    prediction = data.operator.apply(model)
    q = prediction.values
    assert prediction.ids == ("line", "level")
    assert_allclose(q.nominal.m_as(u.uGal), [4, 6], rtol=0, atol=1e-14)
    assert not q[0].uncertainty.missing
    assert q[1].uncertainty.missing
    assert not (q[1] - zero).uncertainty.missing
    with pytest.raises(ValueError, match="operator order"):
        data.operator.apply(model.take(model.ids[::-1]))


def network():
    data = reduced()
    q = data["parents"].values
    data["observations"] = ObservationVector(["line"], Quantity.stack([q[1] - q[0]]))
    del data["rows"]["level"]
    data["reduction"] = dict(
        kind="network",
        datum="A",
        labels=(("gravity", "B"),),
        parameters=data["observations"].values,
        centres_ugal=[5.0, 5.0],
        coefficients=[[-1.0, 1.0]],
    )
    data["evidence"] = {
        k: reading(data["samples"][k], i) for i, k in enumerate("AB", 1)
    }
    return data


@pytest.mark.parametrize("error", ["centre", "coefficient", "duplicate", "datum"])
def test_reject_invalid_network_fit_even_when_tie_agrees(tmp_path, error):
    data = network()
    reduction = data["reduction"]
    if error == "centre":
        reduction["centres_ugal"] = ["5", "5"]
    elif error == "coefficient":
        reduction["coefficients"] = [[-1, True]]
    else:
        # Leave the last column and its signed response unaltered.
        reading = reduction["parameters"][0]
        reduction["parameters"] = Quantity.stack([Quantity.exact(0 * u.uGal), reading])
        if error == "duplicate":
            reduction["labels"] = (("gravity", "B"),) * 2
        else:
            reduction["datum"] = "C"
            reduction["labels"] = (("gravity", "A"), ("gravity", "B"))

    save_record(tmp_path / "tie", data)
    with pytest.raises(ValueError, match="network"):
        read(tmp_path / "tie")


@pytest.mark.parametrize("path", ["occupations", "endpoints", "readings"])
def test_reject_reversed_responses_with_identical_covariance(tmp_path, path):
    data = reduced() if path == "occupations" else network()
    obs = data["observations"]
    values = obs.values
    reversed_values = (-values).with_nominal(values.nominal)
    assert_allclose(
        reversed_values.covariance(reversed_values).m_as(u.uGal**2),
        values.covariance(values).m_as(u.uGal**2),
        atol=0,
        rtol=0,
    )

    if path == "endpoints":
        # The result still agrees with the readings, but not the fitted levels.
        data["reduction"]["parameters"] = reversed_values
    else:
        data["observations"] = ObservationVector(obs.ids, reversed_values)
        if path == "readings":
            # Let the endpoint check pass. Only the parent map exposes the error.
            data["reduction"]["parameters"] = reversed_values

    save_record(tmp_path / "reversed", data)
    with pytest.raises(ValueError, match="signed"):
        read(tmp_path / "reversed")


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("centres_ugal", [5], "dimensions"),
        ("coefficients", [[-1, 1, 0]], "dimensions"),
        ("labels", (("gravity", "B"), ("drift", "meter")), "label"),
    ],
)
def test_network_map_needs_one_entry_per_input(tmp_path, field, value, error):
    # A common zero, a zero coefficient or an unused label could leave
    # the nominal tie unchanged. The stored dimensions still have to agree.
    data = network()
    data["reduction"][field] = value
    save_record(tmp_path / "tie", data)
    with pytest.raises(ValueError, match=error):
        read(tmp_path / "tie")


def test_network_direction_and_parent_decisions(tmp_path):
    data = network()
    save_record(tmp_path / "line", data)
    g = read(tmp_path / "line")
    assert g.rows["line"].parents == ("A", "B")
    assert_allclose(g.observations.values.nominal.m_as(u.uGal), [6])
    data["rows"]["line"]["samples"] = ("B", "A")
    save_record(tmp_path / "reverse", data)
    with pytest.raises(ValueError, match="direction"):
        read(tmp_path / "reverse")
    data["evidence"]["B"]["accepted"] = False
    save_record(tmp_path / "edited", data)
    with pytest.raises(ValueError, match="accepted"):
        read(tmp_path / "edited")


@pytest.mark.parametrize(
    "error",
    [
        "direction",
        "observable",
        "centrifugal",
        "correction_sign",
        "tide_system",
        "correction_basis",
        "schema",
        "height",
        "reference",
        "value",
        "source",
        "order",
        "epoch",
    ],
)
def test_incompatible_or_inconsistent_records(tmp_path, error):
    data = reduced()
    if error == "height":
        data["samples"]["B"]["offset"] = HeightAboveMark("A-bolt", 1 * u.m)
    elif error == "reference":
        del data["evidence"]["A"]["reference"]
    elif error == "order":
        data["rows"]["line"]["samples"] = ("B", "A")
    elif error == "epoch":
        data["samples"]["A"]["epoch"] += Interval(1)
    elif error in ("source", "value"):
        obs = data["observations"]
        q = obs.values
        new = q + 1 * u.uGal if error == "value" else Quantity(q.nominal, uncertainty=1)
        data["observations"] = ObservationVector(obs.ids, new)
    else:
        data[error] = "other"

    save_record(tmp_path / "wrong", data)
    with pytest.raises(ValueError):
        read(tmp_path / "wrong")


@pytest.mark.parametrize("error", ["frame", "mark", "drop"])
def test_conflicting_files(tmp_path, error):
    q = Quantity(1 * u.uGal, uncertainty=1)
    first = absolute("A", q)
    other = absolute("B", q, frame="G" if error == "frame" else "F")
    if error == "drop":
        other["evidence"]["B"]["observation_ids"] = ("dropA",)
    if error == "mark":
        other["samples"]["B"] = b = sample("A", x=6370998)
        other["marks"]["B"] = mark(b)
        other["evidence"]["B"]["report"] = locate(b)
    save_record(tmp_path / "a", first)
    save_record(tmp_path / "b", other)
    with pytest.raises(ValueError):
        read([tmp_path / "a", tmp_path / "b"])


@pytest.mark.parametrize(
    "kind,weights",
    [
        ("difference", (1, -1)),
        ("mean", (0.8, 0.3)),
        ("absolute", (1, 0)),
        ("mean", (np.nan, 0)),
    ],
)
def test_invalid_weights(kind, weights):
    with pytest.raises(ValueError):
        GravityRow(kind, ("A", "B"), weights, ("parent",))


def test_network_rejects_hidden_zero_and_inconsistent_level(tmp_path):
    data = network()
    data["reduction"]["centres_ugal"] = [5.0, 7.0]
    obs = data["observations"]
    data["observations"] = ObservationVector(obs.ids, obs.values - 2 * u.uGal)
    save_record(tmp_path / "centres", data)
    with pytest.raises(ValueError, match="instrument zero"):
        read(tmp_path / "centres")

    data = network()
    data["samples"]["B"]["offset"] = HeightAboveMark("B-bolt", 12 * u.m)
    save_record(tmp_path / "height", data)
    with pytest.raises(ValueError, match="reporting height"):
        read(tmp_path / "height")


@pytest.mark.parametrize(
    "accepted,weight", [("false", 1.0), (True, -3.0), (False, 1.0), (True, 0.5)]
)
def test_bad_drop_weight(tmp_path, accepted, weight):
    data = reduced()
    data["evidence"]["A"]["drops"] = (
        dict(
            id="dropA",
            epoch=data["samples"]["A"]["epoch"],
            accepted=accepted,
            weight=weight,
        ),
    )
    save_record(tmp_path / "drops", data)
    with pytest.raises(ValueError, match="weight"):
        read(tmp_path / "drops")


def test_two_fitted_endpoints_cancel_before_rounding(tmp_path):
    data = network()
    q = Quantity([0, 6, 16] * u.uGal, uncertainty=1.3)
    data["parents"] = ObservationVector(tuple("ABC"), q)
    delta = 2.0**-50
    gain = np.array([[-1.0, 1.0, 0.0], [-1.0 + delta, 0.0, 1.0]])
    beta = propagate([6, 16] * u.uGal, (q, gain))
    data["reduction"].update(
        labels=(("gravity", "B"), ("gravity", "C")),
        parameters=beta,
        coefficients=[(gain[1] - gain[0]).tolist()],
        centres_ugal=[0.0] * 3,
    )
    data["observations"] = ObservationVector(
        ["line"], Quantity.stack([beta[1] - beta[0]])
    )
    data["samples"] = {k: sample(k) for k in "BC"}
    data["rows"]["line"]["samples"] = ("B", "C")
    data["marks"]["C"] = mark(data["samples"]["C"])
    data["evidence"]["C"] = reading(data["samples"]["C"], 3)
    save_record(tmp_path / "tie", data)
    tie = read(tmp_path / "tie").observations.values[0]
    assert_allclose(tie.nominal.m_as(u.uGal), 10)
    assert_allclose(tie.uncertainty.std.m_as(u.uGal), 1.3 * np.sqrt(2), rtol=1e-14)


@pytest.mark.parametrize("key", ["observable", "centrifugal", "correction_sign"])
def test_each_file_must_declare_the_observable(tmp_path, key):
    q = Quantity(1 * u.uGal, uncertainty=1)
    a, b = absolute("A", q), absolute("B", q)
    del b[key]
    save_record(tmp_path / "a", a)
    save_record(tmp_path / "b", b)
    with pytest.raises(ValueError, match="observable"):
        read([tmp_path / "a", tmp_path / "b"])


@pytest.mark.parametrize("record", [network, reduced])
def test_rotating_predictions_at_dated_reporting_heights(tmp_path, record):
    data = record()
    data["samples"]["B"] = b = sample("B", x=6370999 + 100)
    data["marks"]["B"] = mark(b)
    if record is network:
        data["evidence"]["B"] = reading(b, 2)
    else:
        data["evidence"]["B"]["report"] = locate(b)
    save_record(tmp_path / "survey", data)
    survey = read(tmp_path / "survey")
    model = GravityModel(
        name="test",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=3.986e14 * u.m**3 / u.s**2,
        radius=6371 * u.km,
        coefficients=Harmonics([1], [0]),
    )
    result = compare_gravity(
        survey, model, omega=1e-4 * u.rad / u.s, correction_basis="static"
    )

    # Both equatorial samples are one metre above the specified station mark.
    r = np.array([6371000.0, 6371100.0])
    a, b = 1e8 * (3.986e14 / r**2 - 1e-8 * r)
    expected = [b - a]
    if record is reduced:
        expected.append(0.25 * a + 0.75 * b)
    np.testing.assert_allclose(
        result.prediction.values.nominal.m_as(u.uGal), expected, atol=5e-7, rtol=0
    )
    np.testing.assert_allclose(
        result.residuals.values.nominal.m_as(u.uGal),
        survey.observations.values.nominal.m_as(u.uGal) - expected,
        atol=5e-7,
        rtol=0,
    )


def test_imported_row_cancels_shared_signed_error(tmp_path):
    # A, B and C have gains +1, -2 and 0 on one unknown reference.
    # The same archived row must cancel it for observations and models.
    source = Quantity(0 * u.uGal, name="common")
    values = source * np.array([1, -2, 0]) + [3, 7, 11] * u.uGal
    data = absolute("A", values[0])
    for i, key in enumerate("BC", 1):
        record = absolute(key, values[i])
        for label in ("samples", "evidence", "marks"):
            data[label].update(record[label])
    data["parents"] = ObservationVector(tuple("ABC"), values)
    data["rows"] = {
        "m": dict(kind="mean", samples=tuple("ABC"), weights=(0.6, 0.3, 0.1))
    }
    data["observations"] = ObservationVector(("m",), Quantity.exact([5] * u.uGal))
    save_record(tmp_path / "signed", data)
    group = read(tmp_path / "signed")
    result = group.operator.apply(ObservationVector(group.sites.ids, values))

    assert group.rows["m"].parents == ("acqA", "acqB", "acqC")
    assert result.values.uncertainty.std.magnitude[0] == 0
    assert_allclose(result.values.nominal.m_as(u.uGal), [5], rtol=1e-15)


def test_normalised_mean_requires_distinct_parents():
    weights = {"B": 0.5, "A": 0.500000000000009}
    row = GravityRow.mean(weights, parents=["first", "second"])
    assert row.samples == ("B", "A")
    assert sum(row.weights) == 1.0
    assert row.parents == ("first", "second")
    with pytest.raises(ValueError):
        GravityRow.mean(weights, parents=("same", "same"))


def test_exchange_preserves_first_endpoint_and_parent_order(tmp_path):
    # The instrument reference cancels in both ties. Keep B as a shared
    # endpoint and deliberately choose different row and point orders.
    q = Quantity([10, 20, 0] * u.uGal, uncertainty=1) + Quantity(0 * u.uGal)
    line = network()
    line["parents"] = ObservationVector(tuple("ABC"), q)
    line["samples"]["C"] = sample("C")
    line["marks"]["C"] = mark(line["samples"]["C"])
    line["evidence"]["C"] = reading(line["samples"]["C"], 3)
    line["rows"] = {
        key: dict(kind="difference", samples=tuple(key), weights=(-1, 1))
        for key in ("CB", "AB")
    }
    line["observations"] = ObservationVector(
        ("CB", "AB"), Quantity.stack([q[1] - q[2], q[1] - q[0]])
    )
    line["reduction"].update(
        datum="B",
        labels=(("gravity", "A"), ("gravity", "C")),
        parameters=Quantity.stack([q[0] - q[1], q[2] - q[1]]),
        centres_ugal=[10, 10, 10],
        coefficients=[[0, 1, -1], [-1, 1, 0]],
    )
    visits = reduced()
    visits["parents"] = visits["parents"].take(("B", "A"))
    save_record(tmp_path / "line", line)
    save_record(tmp_path / "visits", visits)

    survey = read([tmp_path / "line", tmp_path / "visits"])
    assert survey.observations.ids == ("CB", "AB", "line", "level")
    assert [p.id for p in survey.sites.points.values()] == [
        key + "-bolt/report" for key in "CBABA"
    ]
    assert survey.rows["CB"].parents == tuple("ABC")
    ties = survey.observations.values[:2]
    assert_allclose(ties.nominal.m_as(u.uGal), [20, 10])
    assert_allclose(ties.covariance(ties).m_as(u.uGal**2), [[2, 1], [1, 2]])

    # Corrections arrive in producer site order C,B,A then B,A.
    values = Quantity.exact([10, 20, 40, 7, 3] * u.uGal) + Quantity(0 * u.uGal)
    result = survey.operator.apply(ObservationVector(survey.sites.ids, values))
    assert_allclose(result.values.nominal.m_as(u.uGal), [10, -20, 4, 6], atol=0, rtol=0)
    assert not result.values[:3].uncertainty.missing
    assert result.values[3].uncertainty.missing
    with pytest.raises(ValueError, match="radial"):
        fit_two_mode_gravity(
            survey, body="Earth", radius=6371 * u.km, background=0 * u.uGal
        )

    line["samples"]["unused"] = sample("unused")
    save_record(tmp_path / "extra", line)
    with pytest.raises(ValueError, match="samples"):
        read(tmp_path / "extra")


def test_network_converts_parents_before_subtracting_instrument_zero(tmp_path):
    line = network()
    q = Quantity([100000, 100000.25] * u.uGal, uncertainty=1)
    measured = q.to(u.mGal)
    line["parents"] = ObservationVector(
        ("A", "B"), Quantity.from_responses(measured.nominal, measured.responses)
    )
    difference = Quantity.stack([q[1] - q[0]])
    line["observations"] = ObservationVector(("line",), difference)
    line["reduction"].update(parameters=difference, centres_ugal=[100000, 100000])
    save_record(tmp_path / "converted", line)

    actual = read(tmp_path / "converted").observations.values
    assert_allclose(actual.nominal.m_as(u.uGal), [0.25], atol=0, rtol=0)
    assert_allclose(actual.uncertainty.std.m_as(u.uGal), [np.sqrt(2)], rtol=2e-15)

    # Conversion roundoff is below 2e-10 µGal here. A 1 nGal change to
    # one reading must still invalidate the otherwise consistent fit.
    altered = line["parents"].values + [0, 1e-6] * u.mGal
    line["parents"] = ObservationVector(("A", "B"), altered)
    save_record(tmp_path / "altered", line)
    with pytest.raises(ValueError, match="reduction"):
        read(tmp_path / "altered")


def test_network_rounding_follows_the_archived_reading_unit(tmp_path):
    line = network()
    readings = Quantity([100000, 100000.25] * u.uGal, uncertainty=1).to(u.mGal)
    # The producer differenced the displayed mGal readings. At this level
    # rounding before subtraction exceeds the error in a 0.25 µGal result.
    tie = Quantity.stack([readings[1] - readings[0]])
    line["parents"] = ObservationVector(("A", "B"), readings)
    line["observations"] = ObservationVector(("line",), tie)
    line["reduction"].update(parameters=tie, centres_ugal=[100000, 100000])
    save_record(tmp_path / "display", line)

    actual = read(tmp_path / "display").observations.values
    assert_allclose(actual.nominal.m_as(u.uGal), [0.25], rtol=0, atol=2e-10)

    # In the reverse direction the archived readings are already in µGal.
    # A 1e-11 µGal change exceeds the rounding of the centred subtraction.
    readings = Quantity([100, 100.00025] * u.mGal, uncertainty=0.001).to(u.uGal)
    altered = Quantity.stack([readings[1] - readings[0]]) + 1e-11 * u.uGal
    line["parents"] = ObservationVector(("A", "B"), readings)
    line["observations"] = ObservationVector(("line",), altered)
    line["reduction"]["parameters"] = altered
    save_record(tmp_path / "altered", line)
    with pytest.raises(ValueError, match="reduction"):
        read(tmp_path / "altered")


def test_network_keeps_original_readings_behind_single_precision_display(tmp_path):
    line = network()
    # Both inputs and their difference are exact in µGal. Conversion to
    # single-precision mGal and back would lose part of the difference.
    levels = np.array([100000, 100000.25], dtype=np.float32)
    readings = Quantity.from_responses(u.Quantity(levels, u.uGal), {})
    tie = Quantity.exact([0.25] * u.uGal)
    line["parents"] = ObservationVector(("A", "B"), readings.to(u.mGal))
    line["observations"] = ObservationVector(("line",), tie)
    line["reduction"].update(parameters=tie, centres_ugal=[100000, 100000])
    save_record(tmp_path / "display", line)

    actual = read(tmp_path / "display").observations.values
    assert_allclose(actual.nominal.m_as(u.uGal), [0.25], rtol=0, atol=0)


def test_nonfinite_reduction_check_is_an_invalid_record(tmp_path):
    # The sum of the input and output magnitudes overflows binary64.
    data = absolute("A", Quantity.exact(1e308 * u.uGal))
    save_record(tmp_path / "overflow", data)
    with pytest.raises(ValueError, match="reduction"):
        read(tmp_path / "overflow")


def moving_visit():
    data = absolute("A", Quantity.exact(5 * u.uGal))
    point = data["samples"]["A"]
    year = Interval(31_557_600 * 10**9)
    t = point["epoch"]
    segment = replace(
        point["history"].segments[0],
        end=t + year + year,
        velocity=[0.125, 0, 0] * u.m / u.year,
    )
    p = segment.site.position
    delta = Quantity([2, 0, 0] * u.m, uncertainty=[0.01, 0, 0])
    tie = LocalTie(
        "A-bolt",
        "pillar",
        delta,
        p.ellipsoid,
        p.frame,
        t + Interval(1000000000),
        "survey",
    )
    data["marks"]["A"].update(history=StationHistory([segment]), ties=(tie,))

    target = Site("pillar", replace(p, xyz=p.xyz + delta))
    point.update(
        history=StationHistory([replace(segment, site=target)]),
        offset=HeightAboveMark("pillar", 1 * u.m),
        epoch=t + year,
    )
    data["evidence"]["A"].update(start=t + year, end=t + year, report=locate(point))
    return data


def test_tied_moving_mark_preserves_motion_once_and_tie_error(tmp_path):
    save_record(tmp_path / "tied", moving_visit())
    sites = read(tmp_path / "tied").sites
    # One Julian year of motion plus the 2 m tie and 1 m reporting height.
    assert_allclose(
        sites.xyz.nominal.m_as(u.m).ravel(), [6371002.125, 0, 0], rtol=0, atol=1e-9
    )
    assert_allclose(
        sites.xyz.uncertainty.std.m_as(u.m).ravel(), [0.01, 0, 0], rtol=1e-14, atol=0
    )


def accepted_drop(key, epoch):
    return dict(id="drop" + key, epoch=epoch, accepted=True, weight=1.0)


def read_relocated_visits(original, destination):
    for key, unit in (("A", u.uGal), ("B", u.mGal)):
        saved = load_record(original / key)
        assert saved["observations"].values.nominal.units == unit
        assert saved["evidence"][key]["observation_ids"] == ("drop" + key,)
        (original / key).rename(destination / key)

    # Return the signed quantities so the caller can check them against the
    # original sources, which are unavailable in the fresh interpreter.
    code = """
from thegeodesy.data.records import save_record
from pygeoid.io import read_gravity

survey = read_gravity(["B", "A"], tide_system="zero tide", correction_basis="static")
parents = tuple(survey.rows[k].parents for k in survey.observations.ids)
sites = survey.sites
reports = tuple((p.id, p.position.epoch) for p in sites.points.values())
save_record("result", (survey.observations, parents, reports, sites.xyz, sites.radii))
"""
    subprocess.run([sys.executable, "-I", "-c", code], cwd=destination, check=True)
    return load_record(destination / "result")


def check_moving_sites(xyz, radii, tie, *, step):
    # On the positive X axis, r = 6370999 + 0.125 t + 2 + 1 metres.
    # The fixture's 1 nm bound covers one binary64 ulp at this radius.
    expected = np.array([[6371002.125, 0, 0], [6371002.1875, 0, 0]])[::step]
    assert xyz.nominal.units == radii.nominal.units == u.m
    assert_allclose(xyz.nominal.m_as(u.m).reshape(2, 3), expected, rtol=0, atol=1e-9)
    assert_allclose(radii.nominal.m_as(u.m), expected[:, 0], rtol=0, atol=1e-9)

    # Allow a few binary64 operations for projection, products and subtraction.
    rounding = 8 * np.finfo(float).eps
    cov = radii.covariance(radii)
    assert cov.shape == (2, 2)
    assert cov.units == u.m**2
    assert_allclose(cov.magnitude, np.full((2, 2), 0.0001), rtol=rounding, atol=0)
    # Reversing both responses preserves the entire radius covariance.
    signed = radii.covariance(tie.delta[0])
    assert_allclose(signed.m_as(u.m**2), [0.0001, 0.0001], rtol=rounding, atol=0)
    change = radii[1] - radii[0]
    assert_allclose(change.uncertainty.std.m_as(u.m), 0, rtol=0, atol=rounding * 0.01)


def check_occupation_gravity(g, zero, incomplete, *, step):
    # Allow eight epsilons for unit scaling, products and short covariance sums.
    rounding = 8 * np.finfo(float).eps
    assert g.nominal.units == u.uGal
    assert_allclose(g.nominal.magnitude, [10, 13][::step], rtol=rounding, atol=0)
    earlier, later = g[::step]
    difference = later - earlier
    assert earlier.uncertainty.missing == ()
    missing = ("drift",) if incomplete else ()
    assert later.uncertainty.missing == difference.uncertainty.missing == missing
    if incomplete:
        with pytest.raises(ValueError, match="Unknown covariance from drift"):
            g.covariance(g)
        with pytest.raises(ValueError, match="Missing standard uncertainties"):
            difference.uncertainty.std

    cov = g.covariance(g, known_only=incomplete)
    assert cov.shape == (2, 2)
    assert cov.units == u.uGal**2
    assert_allclose(cov.magnitude, [[5, 4], [4, 5]], rtol=rounding, atol=0)
    assert_allclose(g.covariance(zero).m_as(u.uGal**2), [4, 4], rtol=rounding, atol=0)
    variance = difference.covariance(difference, known_only=incomplete)
    assert_allclose(variance.m_as(u.uGal**2), 2, rtol=rounding, atol=0)


@pytest.mark.parametrize("incomplete", [False, True])
def test_moving_occupations_after_relocation(tmp_path, tmp_path_factory, incomplete):
    visit = moving_visit()
    point = visit["samples"]["A"]
    reference = visit["marks"]["A"]
    (tie,) = reference["ties"]
    first = point["epoch"]
    second = first + Interval(31_557_600 * 10**9 // 2)
    zero = Quantity(0 * u.uGal, uncertainty=2)
    a = Quantity(10 * u.uGal, uncertainty=1) + zero
    b = Quantity(13 * u.uGal, uncertainty=1) + zero
    if incomplete:
        b += Quantity(0 * u.uGal, name="drift")

    for key, epoch, value in (("A", first, a), ("B", second, b.to(u.mGal))):
        data = absolute(key, value)
        dated = dict(point, epoch=epoch)
        data["samples"][key] = dated
        data["marks"][key] = reference
        data["evidence"][key].update(
            start=epoch,
            end=epoch,
            report=locate(dated),
            drops=(accepted_drop(key, epoch),),
        )
        save_record(tmp_path / key, data)

    before = read([tmp_path / "A", tmp_path / "B"])
    check_moving_sites(before.sites.xyz, before.sites.radii, tie, step=1)
    check_occupation_gravity(before.observations.values, zero, incomplete, step=1)

    after, parents, reports, xyz, radii = read_relocated_visits(
        tmp_path, tmp_path_factory.mktemp("relocated")
    )
    assert after.ids == before.observations.ids[::-1] == ("B", "A")
    assert parents == tuple(before.rows[k].parents for k in after.ids)
    assert parents == (("acqB",), ("acqA",))
    original = tuple((p.id, p.position.epoch) for p in before.sites.points.values())
    assert reports == original[::-1]
    assert reports == (("pillar/report", second), ("pillar/report", first))
    check_moving_sites(xyz, radii, tie, step=-1)
    check_occupation_gravity(after.values, zero, incomplete, step=-1)


def test_utc_occupation_spanning_leap_second(tmp_path):
    data = absolute("A", Quantity.exact(10 * u.uGal), start="2016-12-31T23:59:59")
    point = data["samples"]["A"]
    start = point["epoch"]
    # Adding SI time in UTC records the conversion through TAI.
    leap = start + Interval(1_000_000_001)
    end = Epoch.from_iso("2017-01-01T00:00:00", scale="utc", precision=0)
    point["epoch"] = leap
    entry = data["evidence"]["A"]
    drop = accepted_drop("A", leap)
    entry.update(end=end, report=locate(point), drops=(drop,))
    save_record(tmp_path / "utc", data)

    (epoch,) = read(tmp_path / "utc").sites.epochs
    saved = load_record(tmp_path / "utc")["evidence"]["A"]
    assert epoch.isoformat() == "2016-12-31T23:59:60.000000001"
    assert (saved["end"] - saved["start"]).nanoseconds == 2_000_000_000
    assert (epoch - saved["start"]).nanoseconds == 1_000_000_001
    assert leap.history
    for actual, original in (
        (saved["start"], start),
        (epoch, leap),
        (saved["drops"][0]["epoch"], leap),
        (saved["end"], end),
    ):
        assert actual.jd1 == original.jd1
        assert actual.jd2 == original.jd2
        assert actual.precision == original.precision
        assert actual.scale == original.scale == "utc"
        assert actual.history == original.history
        assert actual.leap_seconds_sha256 == original.leap_seconds_sha256

    drop["epoch"] = leap.to_scale("tai")
    save_record(tmp_path / "mixed", data)
    with pytest.raises(ValueError, match="scalar UTC epoch"):
        read(tmp_path / "mixed")


def test_ties_follow_their_segments_across_a_gap(tmp_path):
    data = moving_visit()
    mark = data["marks"]["A"]
    point = data["samples"]["A"]
    (segment,) = mark["history"].segments
    (tie,) = mark["ties"]
    t = segment.start
    day = Interval(86400 * 10**9)
    first = replace(segment, end=t + day)
    second = replace(segment, start=t + day + day)
    mark["history"] = StationHistory([first, second])

    # The second survey measured bolt minus pillar. Construct the archived
    # pillar coordinates independently at the original coordinate epoch.
    measured = replace(
        tie,
        start="pillar",
        end="A-bolt",
        epoch=second.start + day,
        delta=Quantity([-3, 0, 0] * u.m, uncertainty=[0.02, 0, 0]),
    )
    mark["ties"] = (tie, measured.reversed())
    p = segment.site.position
    pillar = Site("pillar", replace(p, xyz=p.xyz - measured.delta))
    point["history"] = StationHistory(
        [
            replace(first, site=point["history"].segments[0].site),
            replace(second, site=pillar),
        ]
    )
    data["evidence"]["A"]["report"] = locate(point)
    save_record(tmp_path / "valid", data)

    xyz = read(tmp_path / "valid").sites.xyz
    # 6 370 999 m + 3 m + 0.125 m of motion + 1 m reporting height.
    assert_allclose(
        xyz.nominal.m_as(u.m).ravel(), [6371003.125, 0, 0], rtol=0, atol=1e-9
    )
    assert_allclose(xyz.uncertainty.std.m_as(u.m).ravel(), [0.02, 0, 0], rtol=1e-14)

    mark["ties"] = (replace(tie, epoch=first.end), measured.reversed())
    save_record(tmp_path / "gap", data)
    with pytest.raises(ValueError, match="segment"):
        read(tmp_path / "gap")


@pytest.mark.parametrize(
    "error",
    [
        "marks",
        "tie",
        "response",
        "epoch",
        "scale",
        "frame",
        "height",
        "segment",
        "station",
        "report",
    ],
)
def test_reject_altered_occupation_geometry(tmp_path, error):
    data = moving_visit()
    original = data["marks"]["A"]
    (tie,) = original["ties"]
    if error == "marks":
        del data["marks"]
    elif error == "tie":
        original["ties"] = (replace(tie, delta=[3, 0, 0] * u.m),)
    elif error == "response":
        reversed_error = (-tie.delta).with_nominal(tie.delta.nominal)
        original["ties"] = (replace(tie, delta=reversed_error),)
    elif error == "epoch":
        original["ties"] = (replace(tie, epoch=original["history"].segments[0].end),)
    elif error == "scale":
        original["ties"] = (replace(tie, epoch=tie.epoch.to_scale("tai")),)
    elif error == "frame":
        original["ties"] = (replace(tie, frame="other"),)
    elif error == "segment":
        original["ties"] = (tie, tie)
    elif error == "height":
        data["samples"]["A"]["offset"] = HeightAboveMark("pillar", 1.25 * u.m)
    elif error == "station":
        original["station"] = "B"
    else:
        data["evidence"]["A"]["report"] = locate(sample("A"))
    save_record(tmp_path / "changed", data)
    with pytest.raises(ValueError):
        read(tmp_path / "changed")


@pytest.mark.parametrize(
    "error",
    [
        "missing",
        "sensor",
        "report",
        "height",
        "solution",
        "installation",
        "state",
        "continuity",
        "datum",
        "break",
    ],
)
def test_replay_rejected_reading_outside_tie_endpoints(tmp_path, error):
    data = network()
    point = sample("C")
    data["marks"]["C"] = mark(point)
    rejected = reading(point, 3)
    rejected["accepted"] = False
    data["evidence"]["extra"] = rejected
    save_record(tmp_path / "network", data)
    group = read(tmp_path / "network")
    assert group.rows["line"].parents == ("A", "B")
    assert len(group.sites.ids) == 2

    if error == "missing":
        del data["marks"]["C"]
    elif error == "height":
        changed = HeightAboveMark("C-bolt", Quantity(1 * u.m, uncertainty=0.01))
        rejected.update(report_offset=changed, report=locate(point, offset=changed))
    elif error == "solution":
        rejected["solution"] = "second"
    elif error == "state":
        rejected["state"] = rejected["state"][:2]
    elif error == "continuity":
        rejected["state"] = (*rejected["state"][:2], "")
    elif error == "installation":
        rejected["installation"] = data["evidence"]["A"]["installation"]
    elif error == "datum":
        data["marks"]["C"]["height_datum"] = "other"
    elif error == "break":
        t = point["epoch"] + Interval(1)
        (segment,) = point["history"].segments
        segments = [replace(segment, end=t), replace(segment, start=t)]
        point.update(history=StationHistory(segments), epoch=t)
        data["marks"]["C"] = mark(point)
        rejected.update(reading(point, 3), accepted=False)
    else:
        rejected[error + "_offset"] = HeightAboveMark("C-bolt", 0.7 * u.m)

    save_record(tmp_path / "altered", data)
    with pytest.raises(ValueError):
        read(tmp_path / "altered")


def test_conflicting_tie_reference_across_files(tmp_path):
    a = moving_visit()
    b = moving_visit()
    # Keep the target and all its source identities unchanged. Only the
    # reference for the measured displacement changes between files.
    b["samples"] = dict(B=a["samples"]["A"])
    b["marks"] = dict(B=dict(a["marks"]["A"]))
    (tie,) = b["marks"]["B"]["ties"]
    b["marks"]["B"]["ties"] = (replace(tie, reference="different"),)
    b["evidence"] = dict(
        B=dict(a["evidence"]["A"], acquisition_id="acqB", observation_ids=("dropB",))
    )
    b["observations"] = b["parents"] = ObservationVector(["B"], a["parents"].values)
    b["rows"] = dict(B=dict(kind="absolute", samples=("B",), weights=(1.0,)))
    save_record(tmp_path / "a", a)
    save_record(tmp_path / "b", b)
    read(tmp_path / "b")
    with pytest.raises(ValueError, match="Conflicting mark"):
        read([tmp_path / "a", tmp_path / "b"])


def test_directed_tie_from_geodesic_profile_at_recorded_heights(tmp_path):
    data = network()
    b = data["samples"]["B"]
    (segment,) = b["history"].segments
    # Independent Cartesian control, a quarter of the equator east of A.
    # Both reports are 1 m above their bolts. B is 100 m above the sphere.
    radius = 6371000.0
    pos = replace(segment.site.position, xyz=[0, radius + 99, 0] * u.m)
    site = replace(segment.site, position=pos)
    b["history"] = StationHistory([replace(segment, site=site)])
    data["marks"]["B"] = mark(b)
    data["evidence"]["B"] = reading(b, 2)
    save_record(tmp_path / "line", data)
    survey = read(tmp_path / "line")

    path = GeodesicPath([0, 0] * u.deg, [0, 90] * u.deg, ellipsoid=pos.ellipsoid)
    model = GravityModel(
        name="monopole",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=3.986e14 * u.m**3 / u.s**2,
        radius=radius * u.m,
        coefficients=Harmonics([1], [0]),
    )
    profile = gravity_profile(
        model,
        path,
        [0, np.pi * radius / 2] * u.m,
        height=[0, 100] * u.m,
        frame="F",
        epoch=pos.epoch,
        ids=survey.sites.ids,
        omega=1e-4 * u.rad / u.s,
    )
    prediction = survey.operator.apply(profile.harmonics.magnitude)

    # Allow a few ulps at the Earth radius and the scale of each full
    # reading (~10^9 µGal), before taking the small directed difference.
    assert_allclose(
        profile.sites.xyz.nominal.m_as(u.m),
        survey.sites.xyz.nominal.m_as(u.m),
        atol=3e-9,
        rtol=0,
    )
    g = 3.986e14 * (1 / (radius + 100) ** 2 - 1 / radius**2) - 1e-8 * 100
    assert prediction.ids == ("line",)
    assert_allclose(
        prediction.values.nominal.m_as(u.uGal), [1e8 * g], atol=6e-7, rtol=0
    )
