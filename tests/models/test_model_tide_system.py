"""Check the object path against the signed, radius-dependent correction."""

import subprocess
import sys
from dataclasses import replace
from math import sqrt

import numpy as np
import pytest
from thegeodesy.numerics import Harmonics

from pygeoid import u
from pygeoid.models import GravityModel, ModelSource, convert_tide


@pytest.fixture
def model():
    return GravityModel(
        name="Synthetic",
        body="Earth",
        tide_system="tide-free",
        gm=4e14 * u.m**3 / u.s**2,
        radius=7000 * u.km,
        coefficients=Harmonics(
            [1, 0, 0.002, 0, 0.004, 0.005], [0, 0, -0.003, 0, -0.004, 0.002]
        ),
        errors={
            "formal": Harmonics([0, 0.1, 0.2, 0.3, 0.4, 0.5], [0, 0, 0.1, 0, 0.2, 0.3])
        },
        source=ModelSource("synthetic", "1" * 64),
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_import_order(reverse):
    imports = [
        "from pygeoid.models._model import GravityModel",
        "from pygeoid.models import convert_tide",
    ]
    if reverse:
        imports.reverse()
    subprocess.run(
        [
            sys.executable,
            "-c",
            "; ".join(imports) + "; assert callable(GravityModel.to_tide_system)",
        ],
        check=True,
    )


def test_signed_radius_conversion(model):
    A = -1.9444 / sqrt(5)
    amp = A * u.m**2 / u.s**2
    expected = 0.30190 * A * 7000000 * (7000000 / 6378137) ** 2 / 4e14
    assert expected < 0
    result = model.to_tide_system("zero-tide", amplitude=amp)
    assert result.tide_system == "zero-tide"
    np.testing.assert_allclose(result.coefficients.cosine[3], expected, rtol=3e-15)
    direct = convert_tide(model, "zero-tide", amplitude=amp)
    np.testing.assert_array_equal(
        result.coefficients.cosine, direct.coefficients.cosine
    )
    np.testing.assert_array_equal(
        result.coefficients.cosine[[0, 1, 2, 4, 5]],
        model.coefficients.cosine[[0, 1, 2, 4, 5]],
    )
    np.testing.assert_array_equal(result.coefficients.sine, model.coefficients.sine)
    assert (
        result.source == model.source
        and result.errors["formal"] is model.errors["formal"]
    )
    assert model.coefficients.cosine[3] == 0 and model.tide_system == "tide-free"
    back = result.to_tide_system("tide-free", amplitude=amp)
    np.testing.assert_allclose(
        back.coefficients.cosine, model.coefficients.cosine, atol=1e-22, rtol=0
    )


def test_refusals(model):
    amp = -1 * u.m**2 / u.s**2
    excluded = replace(
        model, coefficients=Harmonics(np.zeros(10), np.zeros(10)), errors={}
    ).select(min_degree=3)
    for invalid, target in [
        (model, "tide-free"),
        (model, "mean-tide"),
        (replace(model, tide_system=None), "zero-tide"),
        (replace(model, body="Moon"), "zero-tide"),
        (model.select(max_degree=1), "zero-tide"),
        (excluded, "zero-tide"),
    ]:
        with pytest.raises(ValueError):
            invalid.to_tide_system(target, amplitude=amp)
    for value in [-1, 1 * u.m]:
        with pytest.raises((TypeError, ValueError)):
            model.to_tide_system("zero-tide", amplitude=value)
    with pytest.raises(TypeError):
        model.to_tide_system("zero-tide")
