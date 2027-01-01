from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest
from thegeodesy import u

from pygeoid.models import GlobalGravityModel


def test_public_file_spectrum_round_trip(tmp_path):
    raw = b"""modelname Synthetic
product_type gravity_field
earth_gravity_constant 8
radius 2
max_degree 2
errors no
norm fully_normalized
tide_system zero_tide
end_of_head
gfc 0 0 1 0
gfc 1 0 -2 0
gfc 1 1 3 4
gfc 2 0 1 0
gfc 2 1 2 -3
gfc 2 2 -4 5
"""
    path = tmp_path / "input.gfc"
    path.write_bytes(raw)
    model = GlobalGravityModel.from_file(path)
    assert model.source.sha256 == sha256(raw).hexdigest()
    assert model.degree == 2
    power = np.array([1.0, 4 + 9 + 16, 1 + 4 + 9 + 16 + 25])
    got = model.degree_spectrum(evaluation_radius=4 * u.m)
    np.testing.assert_allclose(got.power, power, rtol=2e-15)
    # A_n = sqrt(C_n²+S_n²) GM/r (R/r)^n; radial factor (n+1)/r.
    amp = np.sqrt(power) * np.array([2, 1, 0.5])
    np.testing.assert_allclose(got.potential.m_as(u.m**2 / u.s**2), amp, rtol=3e-15)
    np.testing.assert_allclose(
        got.radial.m_as(u.m / u.s**2), amp * np.arange(1, 4) / 4, rtol=3e-15
    )
    labelled = replace(model, frame="synthetic")
    other = labelled.with_reference(gm=16 * u.m**3 / u.s**2, radius=1 * u.m)
    d = labelled.difference_spectrum(
        other,
        min_degree=0,
        max_degree=2,
        gm=model.gm,
        radius=model.radius,
        complete=(True, True),
        evaluation_radius=4 * u.m,
    )
    np.testing.assert_allclose(d.difference, 0, rtol=0, atol=2e-30)
    target = tmp_path / "output.gfc"
    model.select(max_degree=1).to_file(target)
    new = GlobalGravityModel.from_file(target)
    assert (
        new.source.sha256
        == sha256(target.read_bytes()).hexdigest()
        != model.source.sha256
    )
    np.testing.assert_allclose(new.degree_spectrum().power, power[:2], rtol=3e-15)
    assert path.read_bytes() == raw
    prior = target.read_bytes()
    with pytest.raises(ValueError):
        labelled.to_file(target, overwrite=True)
    assert target.read_bytes() == prior
