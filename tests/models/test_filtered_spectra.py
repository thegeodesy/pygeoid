import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models import GlobalGravityModel
from pygeoid.models._band_filter import _band_filter
from pygeoid.models._chart_series import _chart_series


def test_filtered_power_integral_and_radius():
    m = GlobalGravityModel(
        name="M",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=8 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics([1, 0, 2, 0, 0, 3], [0, 0, -1, 0, 0, 4]),
    )
    n, w, f = _band_filter(m, cutoff=1, transition_width=1, complete=True)
    assert n.tolist() == [0, 1, 2] and w.tolist() == [1, 1, 0]
    np.testing.assert_allclose(
        f.coefficients.cosine, [1, 0, 2, 0, 0, 0], atol=0, rtol=0
    )
    x, g = np.polynomial.legendre.leggauss(6)
    lon = np.arange(16) * 2 * np.pi / 16
    expected = 2 + np.sqrt(3) * np.sqrt(1 - x[:, None] ** 2) * (
        2 * np.cos(lon) - np.sin(lon)
    )
    avg = np.dot(g, np.mean(expected**2, axis=1)) / 2
    spectrum = f.degree_spectrum(evaluation_radius=4 * u.m)
    np.testing.assert_allclose(np.sum(spectrum.potential.magnitude**2), avg, rtol=3e-15)
    rescaled = f.with_reference(gm=16 * u.m**3 / u.s**2, radius=1 * u.m)
    d = f.difference_spectrum(
        rescaled,
        min_degree=0,
        max_degree=2,
        gm=f.gm,
        radius=f.radius,
        complete=(True, True),
    )
    np.testing.assert_allclose(d.difference, 0, atol=1e-30, rtol=0)
    assert np.isnan(d.correlation[-1])
    *_, mask = _chart_series(
        f, {0: 1}, degrees=(0, 1, 2), radius=4 * u.m, excluded=(0,)
    )
    assert mask == (True, False, False)
    with pytest.raises(ValueError):
        _band_filter(m, cutoff=3, transition_width=0, complete=True)
