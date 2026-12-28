"""Check the exchange contract using only the shared scientific types."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.data.records import save_record
from thegeodesy.geometry import Ellipsoid, Position, Site
from thegeodesy.metrology import Quantity, propagate
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch, Interval
from thegeodesy.referencing.stations import (
    HeightAboveMark,
    StationHistory,
    StationSegment,
)

from pygeoid.estimation import fit_two_mode_gravity
from pygeoid.io import read_gravity
from pygeoid.models import GravityModel, GravityRow, compare_gravity


def read(paths):
    return read_gravity(paths, tide_system="zero tide", correction_basis="static")


def sample(k, frame="F", x=6370999):
    t = Epoch.from_iso("2025-01-01", scale="utc")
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
        observations=obs,
        parents=obs,
        evidence={
            key: dict(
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
    for key in ("samples", "evidence"):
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
        k: dict(
            point=k,
            source=("file", i),
            state=("relative", "01", "same"),
            accepted=True,
            epoch=data["samples"][k]["epoch"],
        )
        for i, k in enumerate("AB", 1)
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
        other["samples"]["B"] = sample("A", x=6370998)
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
    data["evidence"]["C"] = {
        **data["evidence"]["A"],
        "point": "C",
        "source": ("file", 3),
    }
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
    data["samples"]["B"] = sample("B", x=6370999 + 100)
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
        for label in ("samples", "evidence"):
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
    line["evidence"]["C"] = dict(line["evidence"]["A"], point="C", source=("file", 3))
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
