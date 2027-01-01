from dataclasses import replace

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models import GlobalGravityModel
from pygeoid.models._tide_pair import _tide_pair


def test_tide():
    m = GlobalGravityModel(
        name="X",
        body="Earth",
        frame="F",
        tide_system="tide-free",
        gm=4e14 * u.m**3 / u.s**2,
        radius=6e6 * u.m,
        coefficients=Harmonics([1, 0, 0, 0, 0, 0], [0] * 6),
    )
    kw = dict(
        gm=m.gm,
        radius=m.radius,
        target="zero-tide",
        amplitude=-0.8 * u.m**2 / u.s**2,
        k20=0.3,
        min_degree=0,
        max_degree=2,
        complete=(True, True),
        processing_radii=(m.radius, m.radius),
    )
    z = m.to_tide_system("zero-tide", amplitude=kw["amplitude"], k20=0.3)
    a, b = _tide_pair(m, z, **kw)
    assert a.coefficients.cosine[3] < 0
    np.testing.assert_array_equal(a.coefficients.cosine, b.coefficients.cosine)
    with pytest.raises(ValueError):
        _tide_pair(m, replace(z, tide_system=None), **kw)

    errors = Harmonics([0, 0, 0, 1, 0, 0], [0] * 6)
    changed = replace(m, errors={"formal": errors, "calibrated": errors})
    common = kw | dict(
        gm=m.gm / 2, radius=m.radius / 2, processing_radii=(m.radius / 2, m.radius / 2)
    )
    converted, _ = _tide_pair(changed, z, **common)
    expected = -0.8 * 0.3 * 3e6 * (3e6 / 6378137) ** 2 / 2e14
    assert converted.coefficients.cosine[3] == pytest.approx(expected, rel=2e-15, abs=0)
    for key in changed.errors:
        assert converted.errors[key].cosine[3] == 8
    back, _ = _tide_pair(converted, changed, **(common | dict(target="tide-free")))
    assert back.coefficients.cosine[3] == 0
    with pytest.raises(ValueError, match="C20"):
        _tide_pair(m.select(max_degree=1), z, **(kw | dict(max_degree=1)))

    # An unrequested term need not fit the common expansion reference.
    large = replace(
        m,
        tide_system="zero-tide",
        coefficients=Harmonics([1, 0, 0, 1e308, 0, 0], [0] * 6),
    )
    trimmed, _ = _tide_pair(large, z, **(common | dict(max_degree=1)))
    assert trimmed.degree == 1 and trimmed.coefficients.cosine[0] == 2


def test_original_processing_radius_survives_rescaling():
    source = GlobalGravityModel(
        name="Zonal",
        body="Earth",
        frame="F",
        tide_system="tide-free",
        gm=4e14 * u.m**3 / u.s**2,
        radius=6e6 * u.m,
        coefficients=Harmonics([1, 0, 0, 0, 0, 0], [0] * 6),
        errors={"formal": Harmonics([0, 0, 0, 1, 0, 0], [0] * 6)},
    )
    # Determine the C20 correction from the external potential at r,
    # with the Love response defined at the original processing radius.
    r = 7e6
    potential = -0.8 * 0.3 * (6e6 / 6378137) ** 2 * (6e6 / r) ** 3
    reference = source.to_tide_system(
        "zero-tide", amplitude=-0.8 * u.m**2 / u.s**2, k20=0.3
    )
    options = dict(
        gm=2e14 * u.m**3 / u.s**2,
        radius=1.5e6 * u.m,
        amplitude=-0.8 * u.m**2 / u.s**2,
        k20=0.3,
        min_degree=0,
        max_degree=2,
        complete=(True, True),
        processing_radii=(source.radius, source.radius),
    )
    left, right = _tide_pair(source, reference, target="zero-tide", **options)
    assert left.coefficients.cosine[3] == right.coefficients.cosine[3]
    restored = left.coefficients.cosine[3] * (2e14 / r) * (1.5e6 / r) ** 2
    assert restored == pytest.approx(potential, rel=3e-15, abs=0)
    assert left.errors["formal"].cosine[3] == 32
    assert source.coefficients.cosine[3] == 0
    back, _ = _tide_pair(left, source, target="tide-free", **options)
    assert back.coefficients.cosine[3] == 0
    with pytest.raises(ValueError):
        _tide_pair(
            source,
            reference,
            target="zero-tide",
            **(options | {"processing_radii": (source.radius,)}),
        )
