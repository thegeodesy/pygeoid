import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.fields import FieldSites
from thegeodesy.geometry import Ellipsoid, paired_sites
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch

from pygeoid.models import GlobalGravityModel, evaluate_model
from pygeoid.models._site_field import _site_field


def test_sample():
    model = GlobalGravityModel(
        name="X",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics([1, 0, 0.1], [0, 0, 0]),
    )
    pts = paired_sites(
        ["x", "x", "pole"],
        [0, 0, 90] * u.deg,
        [0, 0, 90] * u.deg,
        [0, 0, 0] * u.m,
        ellipsoid=Ellipsoid("S", "Earth", 2 * u.m, 0),
        frame="F",
        epoch=Epoch(2451545, scale="tt"),
    )
    sites = FieldSites(dict(zip(("a", "b", "c"), pts, strict=True)))
    result, mask = _site_field(
        model, sites, tide_system="zero-tide", mask=[False, True, False]
    )
    assert result.inward.ids == sites.ids
    assert result.inward.mask == result.magnitude.mask == (False, True, False)
    assert result.field.samples.rows.mask == result.inward.mask
    assert all(
        row.mask == result.inward.mask for row in result.field.gradient.components
    )
    assert result.inward.active.ids == ("a", "c")
    np.testing.assert_array_equal(mask, [False, True, False])
    expected = [1 + 2 * np.sqrt(3) * 0.1, 1 + 2 * np.sqrt(3) * 0.1, 1]
    np.testing.assert_allclose(
        result.inward.values.nominal.m_as(u.m / u.s**2), expected, atol=1e-14
    )
    evaluation = evaluate_model(
        model, [0, 0, 90] * u.deg, [0, 0, 90] * u.deg, [2] * 3 * u.m
    )
    np.testing.assert_allclose(
        result.inward.values.nominal.magnitude,
        -evaluation.harmonics.field.outward.magnitude,
        atol=1e-14,
    )
    with pytest.raises(ValueError, match="convention"):
        _site_field(model, sites, tide_system=None, mask=mask)
