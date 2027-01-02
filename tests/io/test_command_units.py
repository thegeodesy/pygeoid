import csv
from io import StringIO

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.geometry import Ellipsoid
from thegeodesy.metrology import Quantity
from thegeodesy.referencing import Epoch

from pygeoid.io._command_units import _command_units
from pygeoid.io._point_results import _stream_point_results
from pygeoid.io._point_rows import _decode_point_rows
from pygeoid.io._point_sites import _point_sites


def _vector(values, unit, ids=("1", "2", "3"), mask=(False, True, False)):
    return ObservationVector(ids, Quantity.exact(np.asarray(values) * unit), mask)


def test_scale_named_vectors_and_exchange_headers():
    acceleration = u.m / u.s**2
    potential = u.m**2 / u.s**2
    channels = {
        "potential": _vector([3, 0, -5], potential, mask=(False,) * 3),
        "gradient_x": _vector([-2, 4, -0.0], acceleration),
        "inward": _vector([2, 3, 0], acceleration, mask=(False,) * 3),
        "rr": _vector([-3e-9, 2e-9, 0], u.s**-2),
    }
    units = {
        "rr": u.E,
        "gradient_x": u.mGal,
        "potential": potential,
        "inward": acceleration,
    }
    converted, labels = _command_units(
        channels, units=units, second_derivatives=("rr",)
    )
    assert tuple(converted) == tuple(labels) == tuple(units)
    expected = {
        "rr": [-3, 2, 0],
        "gradient_x": [-200000, 400000, -0.0],
        "potential": [3, 0, -5],
        "inward": [2, 3, 0],
    }
    for name, v in converted.items():
        assert v.ids == channels[name].ids and v.mask == channels[name].mask
        assert v.values.nominal.units == labels[name] == units[name]
        assert v.values.original_unit == channels[name].values.original_unit
        np.testing.assert_allclose(
            v.values.nominal.magnitude, expected[name], rtol=3e-15, atol=0
        )
    assert np.signbit(converted["gradient_x"].values.nominal.magnitude[-1])
    np.testing.assert_array_equal(
        channels["gradient_x"].values.nominal.magnitude, [-2, 4, -0.0]
    )
    assert channels["gradient_x"].values.original_unit == acceleration

    rows = _decode_point_rows(
        ["a 0 0", "b 10 20", "a 30 40"],
        identifier=True,
        axis_order="lat-lon",
        height=False,
        delimiter="whitespace",
        longitude_bounds=(-180, 180),
        duplicate_ids="allow",
    )
    rows, sites = _point_sites(
        rows,
        ellipsoid=Ellipsoid("S", "Earth", 6e6 * u.m, 0),
        frame="F",
        epoch=Epoch(2451545, scale="tt"),
        missing_height=0 * u.m,
    )
    stream = StringIO()
    count, metadata = _stream_point_results(
        stream,
        rows,
        sites,
        converted,
        units=labels,
        coordinates={"height": u.m},
        missing="NA",
        mask_reasons={"rr": {"2": "absent"}, "gradient_x": {"2": "absent"}},
    )
    table = list(csv.reader(StringIO(stream.getvalue())))
    assert count == 3
    assert table[0] == ["id", "height [meter]"] + [
        f"{k} [{v}]" for k, v in units.items()
    ]
    assert table[1][:2] == ["1", "NA"]
    np.testing.assert_allclose(
        [float(x) for x in table[1][2:]], [-3, -200000, 3, 2], rtol=3e-15, atol=0
    )
    assert table[2] == ["2", "NA", "NA", "NA", "0.0", "3.0"]
    assert table[3] == ["3", "NA", "0.0", "-0.0", "-5.0", "0.0"]
    assert metadata[1][2] == {"rr": "absent", "gradient_x": "absent"}


def test_si_identity_and_explicit_second_derivative():
    values = _vector([0, 1e-12, -2e-9], u.s**-2)
    channels = {"zz": values}
    result, units = _command_units(
        channels, units={"zz": u.s**-2}, second_derivatives=("zz",)
    )
    assert units == {"zz": u.s**-2}
    np.testing.assert_array_equal(
        result["zz"].values.nominal.magnitude, values.values.nominal.magnitude
    )
    assert result["zz"].mask == values.mask
    # SI identity can be repeated without introducing a numerical scale.
    repeated, _ = _command_units(result, units=units, second_derivatives=("zz",))
    np.testing.assert_array_equal(
        repeated["zz"].values.nominal.magnitude, values.values.nominal.magnitude
    )


def test_reject_double_scaling_and_dimensions():
    a = u.m / u.s**2
    v = _vector([1, 0, -1], a)
    scaled, units = _command_units({"gradient_z": v}, units={"gradient_z": u.mGal})
    with pytest.raises(ValueError, match="unscaled SI"):
        _command_units(scaled, units=units)
    rr = {"rr": _vector([1e-9, 0, -1e-9], u.s**-2)}
    scaled, units = _command_units(rr, units={"rr": u.E}, second_derivatives=("rr",))
    with pytest.raises(ValueError, match="unscaled SI"):
        _command_units(scaled, units=units, second_derivatives=("rr",))
    for bad in (u.E, u.s, u.cm / u.s**2, "mGal"):
        with pytest.raises(ValueError, match="output unit"):
            _command_units({"gradient_z": v}, units={"gradient_z": bad})
    with pytest.raises(ValueError, match="unscaled SI"):
        _command_units({"potential": v}, units={"potential": u.m**2 / u.s**2})
    with pytest.raises(ValueError, match="output unit"):
        _command_units(rr, units={"rr": u.mGal}, second_derivatives=("rr",))
    with pytest.raises(ValueError, match="Unknown"):
        _command_units(rr, units={"rr": u.E})
    with pytest.raises(ValueError, match="second derivative"):
        _command_units(
            {"gradient_z": v},
            units={"gradient_z": u.E},
            second_derivatives=("gradient_z",),
        )
    with pytest.raises(ValueError, match="declaration"):
        _command_units({"gradient_z": v}, units={})
    with pytest.raises(ValueError, match="unscaled SI"):
        _command_units(
            {"gradient_z": _vector([100, 0, -100], u.cm / u.s**2)},
            units={"gradient_z": u.mGal},
        )
    with pytest.raises(ValueError):
        _command_units({"inward": _vector([1e308, 0, 0], a)}, units={"inward": u.mGal})


def test_uncertainties_scale_without_losing_covariance():
    a = u.m / u.s**2
    c = np.array([[4e-4, -1e-4], [-1e-4, 9e-4]])
    q = Quantity([-2, 0] * a, covariance=c * a**2)
    v = ObservationVector(("1", "2"), q, (False, True))
    unknown = ObservationVector(("1", "2"), Quantity([0, 3] * a))
    converted, _ = _command_units(
        {"gradient_y": v, "magnitude": unknown},
        units={"gradient_y": u.mGal, "magnitude": u.mGal},
    )
    out = converted["gradient_y"].values
    np.testing.assert_allclose(
        out.covariance(out).m_as(u.mGal**2), c * 1e10, rtol=3e-15, atol=0
    )
    np.testing.assert_allclose(
        out.uncertainty.std.m_as(u.mGal), [2000, 3000], rtol=3e-15, atol=0
    )
    np.testing.assert_array_equal(
        converted["magnitude"].values.uncertainty.missing,
        unknown.values.uncertainty.missing,
    )
    assert converted["gradient_y"].mask == v.mask


def test_existing_command_channels_use_the_si_contract():
    from thegeodesy.fields import FieldSites
    from thegeodesy.geometry import paired_sites
    from thegeodesy.numerics import Harmonics

    from pygeoid.io._evaluate_cli import _channels
    from pygeoid.models import GlobalGravityModel

    m = GlobalGravityModel(
        name="Monopole",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics([1], [0]),
    )
    points = paired_sites(
        ["a"],
        [0] * u.deg,
        [0] * u.deg,
        [0] * u.m,
        ellipsoid=Ellipsoid("S", "Earth", 2 * u.m, 0),
        frame="F",
        epoch=Epoch(2451545, scale="tt"),
    )
    site = FieldSites({"1": points[0]})
    result = m.evaluate_sites(
        site, tide_system="zero-tide", mask=[False], pole_longitudes={}
    )
    channels = _channels(result, ("potential", "gradient", "inward", "magnitude"))
    units = {k: u.m**2 / u.s**2 if k == "potential" else u.mGal for k in channels}
    converted, _ = _command_units(channels, units=units)
    # Independent V=GM/r, grad(V)=(-GM/r²,0,0), inward=GM/r².
    expected = [2, -100000, 0, 0, 100000, 100000]
    np.testing.assert_allclose(
        [v.values.nominal.magnitude[0] for v in converted.values()],
        expected,
        atol=2e-10,
        rtol=0,
    )


def test_ambiguous_gradient_alias_cannot_be_declared_as_curvature():
    with pytest.raises(ValueError):
        _command_units(
            {"gradient_x ": _vector([1, 2, 3], u.s**-2)},
            units={"gradient_x ": u.E},
            second_derivatives=("gradient_x ",),
        )
