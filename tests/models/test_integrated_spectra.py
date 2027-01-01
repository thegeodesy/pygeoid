import numpy as np
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models import GlobalGravityModel, evaluate_model
from pygeoid.models._degree_amplitude import _degree_amplitude
from pygeoid.models._paired_power import _paired_power


def test_integral():
    kw = dict(
        name="X",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=8 * u.m**3 / u.s**2,
        radius=2 * u.m,
    )
    h = Harmonics([0, 0, 2, 0, 0, 3], [0, 0, -1, 0, 0, 4])
    m = GlobalGravityModel(**kw, coefficients=h)
    x, w = np.polynomial.legendre.leggauss(6)
    lon = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    lat = np.arcsin(x)[:, None] + np.zeros_like(lon)[None, :]
    lam = lon[None, :] + np.zeros_like(x)[:, None]
    c = np.sqrt(1 - x * x)[:, None]
    Y1 = np.sqrt(3) * c * (2 * np.cos(lam) - np.sin(lam))
    Y2 = np.sqrt(15) / 2 * c * c * (3 * np.cos(2 * lam) + 4 * np.sin(2 * lam))
    V1 = Y1
    V2 = 0.5 * Y2
    V = V1 + V2
    g = -0.5 * V1 - 0.75 * V2
    r = evaluate_model(m, lat * u.rad, lam * u.rad, 4 * u.m).harmonics.field
    np.testing.assert_allclose(r.potential.magnitude, V, rtol=0, atol=2e-14)
    np.testing.assert_allclose(r.outward.magnitude, g, rtol=0, atol=2e-14)
    _, p, a, _, _ = _degree_amplitude(m, 4 * u.m)

    # Six Gauss nodes and 16 azimuths integrate products through degree four.
    def energy(field):
        return np.sum(w * np.mean(field**2, axis=1)) / 2

    np.testing.assert_allclose(np.sum(p.magnitude**2), energy(V), rtol=3e-15)
    np.testing.assert_allclose(np.sum(a.magnitude**2), energy(g), rtol=3e-15)
    delta = np.sqrt(15) / 4 * c**2 * np.sin(2 * lam)
    for coefficients, residual in (
        (Harmonics(-h.cosine, -h.sine), 2 * V),
        (Harmonics([0] * 6, [0] * 6), V),
        (Harmonics(h.cosine, [0, 0, -1, 0, 0, 3]), delta),
    ):
        other = GlobalGravityModel(**kw, coefficients=coefficients)
        _, _, _, diff, corr = _paired_power(m, other, complete=True)
        np.testing.assert_allclose(diff @ [4, 1, 0.25], energy(residual), rtol=3e-15)
        assert np.isnan(corr[0])
