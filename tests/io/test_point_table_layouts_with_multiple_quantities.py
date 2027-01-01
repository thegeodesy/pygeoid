import csv
from io import StringIO

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.fields import FieldSites
from thegeodesy.geometry import Ellipsoid
from thegeodesy.metrology import Quantity
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch

from pygeoid.io._point_layout import PointTable
from pygeoid.models import GlobalGravityModel


def settings(**overrides):
    return (
        dict(
            roles=("latitude", "longitude"),
            angle_unit=u.deg,
            height_unit=u.m,
            delimiter="whitespace",
            longitude_bounds=(-180, 180),
            duplicate_ids="allow",
            ellipsoid=Ellipsoid("S", "Earth", 2 * u.m, 0),
            frame="F",
            epoch=Epoch(2451545, scale="tt"),
            missing_height=0 * u.m,
            max_rows=10,
            line_limit=100,
        )
        | overrides
    )


def read(text, **kw):
    return PointTable.from_stream(StringIO(text), **settings(**kw))


@pytest.mark.parametrize("identifier", [False, True])
@pytest.mark.parametrize("height", [False, True])
@pytest.mark.parametrize(
    "order", [("latitude", "longitude"), ("longitude", "latitude")]
)
@pytest.mark.parametrize("bounds", [(-180, 180), (0, 360)])
def test_layouts_and_multiple_functionals(identifier, height, order, bounds):
    roles = (("id",) if identifier else ()) + order + (("height",) if height else ())
    # Longitudes in either convention denote the same physical locations,
    # including the antimeridian, and are not numerically normalised in rows.
    lons = [230, 180] if bounds[0] == 0 else [-130, -180]
    latitudes = [15, -35]
    heights = [0, 1] if height else [0, 0]
    records = [
        dict(id="001", latitude=lat, longitude=lon, height=h)
        for lat, lon, h in zip(latitudes, lons, heights, strict=True)
    ]
    text = "\n\n".join(" ".join(str(row[k]) for k in roles) for row in records)
    table = read(text, roles=roles, longitude_bounds=bounds)
    assert table.sites.ids == ("1", "3")
    assert [row.identifier for row in table.rows] == ["001" if identifier else None] * 2
    assert [row.latitude for row in table.rows] == latitudes
    assert [row.longitude for row in table.rows] == lons
    assert [row.height for row in table.rows] == (heights if height else [None, None])
    # Independent Cartesian conversion on the synthetic sphere: catches
    # latitude/longitude swaps or incorrect conversion independently of model.
    phi, lam = np.deg2rad(latitudes), np.deg2rad(lons)
    radii = 2 + np.array(heights)
    xyz = radii[:, None] * np.column_stack(
        (np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi))
    )
    np.testing.assert_allclose(
        table.sites.xyz.nominal.m_as(u.m).reshape(2, 3), xyz, atol=5e-15, rtol=0
    )
    m = GlobalGravityModel(
        name="Synthetic",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics([1], [0]),
    )
    eval_kw = dict(tide_system="zero-tide", pole_longitudes={})
    model_result = m.evaluate_sites(table.sites, mask=[False, False], **eval_kw)
    pu, gu = u.m**2 / u.s**2, u.cm / u.s**2
    potential = model_result.gravitational_potential
    down = model_result.gravitational_acceleration.components[2]
    # Independently evaluate each site, compare with one joint model evaluation.
    for i, key in enumerate(table.sites.ids):
        other = m.evaluate_sites(
            FieldSites({key: table.sites.points[key]}), mask=[False], **eval_kw
        )
        assert other.gravitational_potential.values.nominal.m_as(pu)[
            0
        ] == pytest.approx(potential.values.nominal.m_as(pu)[i], abs=2e-14, rel=0)
        assert other.gravitational_acceleration.components[2].values.nominal.m_as(gu)[
            0
        ] == pytest.approx(down.values.nominal.m_as(gu)[i], abs=2e-12, rel=0)
    np.testing.assert_allclose(
        potential.values.nominal.m_as(pu), 4 / radii, atol=2e-14, rtol=0
    )
    np.testing.assert_allclose(
        down.values.nominal.m_as(gu), 400 / radii**2, atol=2e-12, rtol=0
    )

    # Down channel arrives with opposite ID order and different units.
    channels = {
        "potential": potential,
        "down": ObservationVector(
            table.sites.ids[::-1], Quantity.exact(down.values.nominal[::-1])
        ),
    }
    write_kw = dict(
        coordinates={"longitude": u.deg, "height": u.m}, missing="NA", mask_reasons={}
    )
    units = {"down": gu, "potential": pu}
    out = StringIO()
    count, metadata = table.write_results(out, channels, units=units, **write_kw)
    assert count == 2
    assert [entry[0] for entry in metadata] == list(table.rows)
    rows = list(csv.reader(StringIO(out.getvalue())))
    assert rows[0][0] == "id"
    assert rows[0][3:] == [f"down [{gu}]", f"potential [{pu}]"]
    assert [row[0] for row in rows[1:]] == ["1", "3"]
    assert [float(row[1]) for row in rows[1:]] == lons
    assert [row[2] for row in rows[1:]] == (
        [str(float(h)) for h in heights] if height else ["NA", "NA"]
    )
    assert [float(row[3]) for row in rows[1:]] == pytest.approx(
        400 / radii**2, abs=2e-12, rel=0
    )
    assert [float(row[4]) for row in rows[1:]] == pytest.approx(
        4 / radii, abs=2e-14, rel=0
    )
    # Verify joint writer versus the same channels independently, exact bytes
    # per rendered field: only column selection changes.
    for col, name in enumerate(units, start=3):
        solo = StringIO()
        table.write_results(
            solo, {name: channels[name]}, units={name: units[name]}, **write_kw
        )
        single = list(csv.reader(StringIO(solo.getvalue())))
        assert [row[col] for row in rows] == [row[3] for row in single]


@pytest.mark.parametrize("separator", ["whitespace", ",", ";", "\t"])
def test_separators_units_and_zero_missing(separator):
    sep = " " if separator == "whitespace" else separator
    args = dict(delimiter=separator, angle_unit=u.rad, height_unit=u.km)
    absent = read(sep.join(["0", "0.5"]), **args)
    explicit = read(
        sep.join(["0", "0.5", "0"]), roles=("latitude", "longitude", "height"), **args
    )
    higher = read(
        sep.join(["0", "0.5", "0.001"]),
        roles=("latitude", "longitude", "height"),
        **args,
    )
    assert absent.rows[0].height is None and explicit.rows[0].height == 0
    assert higher.rows[0].height == 1
    assert absent.rows[0].longitude == pytest.approx(np.rad2deg(0.5), abs=1e-14)
    np.testing.assert_array_equal(
        absent.sites.xyz.nominal.magnitude, explicit.sites.xyz.nominal.magnitude
    )
    assert higher.sites.radii.nominal.m_as(u.m)[0] == pytest.approx(3, abs=2e-15)
    with pytest.raises(ValueError, match="height"):
        read(sep.join(["0", "0.5"]), missing_height=None, **args)


def test_invalid_rows_and_source_line():
    with pytest.raises(ValueError, match="line 3"):
        read("1 2\n\n91 0\n")
    with pytest.raises(ValueError, match="line 3"):
        read("1 2\n\n0 361\n", longitude_bounds=(0, 360))
    with pytest.raises(ValueError, match="Duplicate identifier.*line 3"):
        read(
            "A 1 2\n\nA 3 4\n",
            roles=("id", "latitude", "longitude"),
            duplicate_ids="reject",
        )
    for text in ("0,10", "0", "0 10 1", "0 nan", "0 1e-999", "90.000000000000001 0"):
        with pytest.raises(ValueError):
            read(text)
    with pytest.raises(ValueError):
        read("20;10", delimiter=",")
    with pytest.raises(ValueError):
        read("0,1", delimiter=",", roles=("longitude", "longitude"))
    with pytest.raises(ValueError, match="budget"):
        read("0 0\n\n0 0", max_rows=2)


def test_masked_results_and_preflight():
    table = read(
        "A 1 2\n\nA 3 4", roles=("id", "latitude", "longitude"), missing_height=1 * u.m
    )
    units = {"a": u.m, "b": u.m}
    channels = {
        "a": ObservationVector(("3", "1"), Quantity.exact([3, 1] * u.m)),
        "b": ObservationVector(("1", "3"), Quantity.exact([0, 2] * u.m), (True, False)),
    }
    stream = StringIO()
    opts = dict(units=units, coordinates={"height": u.m}, missing="NA")
    with pytest.raises(ValueError, match="reasons"):
        table.write_results(stream, channels, mask_reasons={}, **opts)
    assert stream.getvalue() == ""
    count, meta = table.write_results(
        stream, channels, mask_reasons={"b": {"1": "synthetic exclusion"}}, **opts
    )
    assert count == 2
    assert meta[0][0].identifier == "A"
    assert meta[0][2] == {"b": "synthetic exclusion"}
    assert list(csv.reader(StringIO(stream.getvalue())))[1:] == [
        ["1", "NA", "1.0", "NA"],
        ["3", "NA", "3.0", "2.0"],
    ]
    with pytest.raises(ValueError, match="ordered IDs"):
        PointTable(table.rows[::-1], table.sites)


def test_unordered_field_roles_cannot_choose_coordinate_axes():
    with pytest.raises(ValueError, match="ordered"):
        read("15 20\n", roles={"latitude", "longitude"})
