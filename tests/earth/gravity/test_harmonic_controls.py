"""Independent controls for real harmonics, signed residuals and EGM96."""

import tarfile
from pathlib import Path

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import CartesianDifferential

pytest.importorskip("pyshtools")

from pyshtools.shio import read_icgem_gfc
from thegeodesy import u as units
from thegeodesy.geometry import Ellipsoid
from thegeodesy.gravity import LevelEllipsoid

from pygeoid.earth.gravity.ggm import GlobalGravityFieldModel
from pygeoid.geometry import Position

R = 6_400_000.0
GM = 4.096e14
SPHERE = LevelEllipsoid(
    Ellipsoid("sphere", "Earth", R * units.m, 0),
    GM * units.m**3 / units.s**2,
    0 * units.rad / units.s,
)


def sectoral(tide=None):
    coeff = np.zeros((2, 3, 3))
    coeff[0, 0, 0] = 1
    coeff[:, 2, 2] = 2e-5 * np.array([2, -3]) / np.sqrt(15)
    return GlobalGravityFieldModel(
        coeff * u.one, GM * u.m**3 / u.s**2, R * u.m, ell=SPHERE, tide_system=tide
    )


def test_sectoral_signed_functionals():
    # T = GM/r (R/r)^2 cos²(phi) (2 cos(2λ) - 3 sin(2λ)) 10^-5
    model = sectoral()
    phi, lam = np.deg2rad([[0, 30, -45, 0], [0, 45, 110, 0]])
    r = R * np.array([1, 1.25, 1.1, 1])
    sites = Position.from_spherical(phi * u.rad, lam * u.rad, r * u.m)
    c, s = np.cos(2 * lam), np.sin(2 * lam)
    scale = (R / r) ** 2 * 1e-5
    t = GM / r * scale * np.cos(phi) ** 2 * (2 * c - 3 * s)
    xi = scale * np.sin(2 * phi) * (2 * c - 3 * s)
    eta = 2 * scale * np.cos(phi) * (2 * s + 3 * c)
    g = GM / r**2

    # Conversion to and from the local spherical basis adds rounding.
    for evaluate, unit, expected in (
        (model.anomalous_potential, u.m**2 / u.s**2, t),
        (model.gravity_disturbance_sa, u.m / u.s**2, 3 * t / r),
        (model.gravity_anomaly_sa, u.m / u.s**2, t / r),
        (model.vertical_deflection_ns, u.rad, xi),
        (model.vertical_deflection_ew, u.rad, eta),
        (model.gravity, u.m / u.s**2, np.hypot(g + 3 * t / r, g * np.hypot(xi, eta))),
    ):
        np.testing.assert_allclose(
            evaluate(sites).to_value(unit), expected, atol=2e-19, rtol=2e-14
        )


def test_permanent_tide_sign_and_scale():
    site = Position.from_spherical(90, 0, R * u.m)
    with pytest.raises(ValueError):
        sectoral().to_tide_system("zero-tide")

    model = sectoral("non-tidal")
    model.to_tide_system("zero-tide")
    # IERS k20 and the permanent tide potential used in this convention.
    offset = -1.9444 * 0.30190 * (R / 6378137) ** 2 * np.sqrt(5)
    assert model.anomalous_potential(site).value == pytest.approx(offset, rel=2e-15)
    model.to_tide_system("non-tidal")
    assert model.anomalous_potential(site).value == pytest.approx(0, abs=1e-15)


@pytest.fixture(scope="module")
def egm96(tmp_path_factory):
    archive = Path(__file__).parent / "data/egm96.gfc.tar.gz"
    path = tmp_path_factory.mktemp("harmonics") / "egm96.gfc"
    with tarfile.open(archive) as data:
        path.write_bytes(data.extractfile("egm96.gfc").read())
    return read_icgem_gfc(str(path))


@pytest.mark.parametrize("degree", [0, 2, 72, 360])
def test_egm96_axis_from_zonal_and_order_one_sums(egm96, degree):
    coefficients, gm, a = egm96
    model = GlobalGravityFieldModel(
        coefficients * u.one,
        gm * u.m**3 / u.s**2,
        a * u.m,
        lmax=degree,
    )
    sign = np.array([[1], [-1]])
    r = np.array([[a], [a + 250_000]])
    sites = Position.from_spherical([90, -90], [29, 245], r.ravel() * u.m)
    n = np.arange(degree + 1)
    # P_n(±1)=(±1)^n, P'_n(±1)=(±1)^(n+1) n(n+1)/2.
    zonal = gm / r * (sign * a / r) ** n * np.sqrt(2 * n + 1)
    v = zonal * coefficients[0, : degree + 1, 0]
    xy = sign * zonal / r * np.sqrt(n * (n + 1) / 2)
    expected = np.vstack(
        [
            (xy @ coefficients[:, : degree + 1, 1].T).T,
            (-sign / r * ((n + 1) * v).sum(axis=1, keepdims=True)).ravel(),
        ]
    )
    # Allow for rounding in the recurrence while resolving the much
    # smaller horizontal components (absolute tolerance 0.0002 microgal).
    gradient = model._gravitational.differential(sites, CartesianDifferential)
    np.testing.assert_allclose(
        gradient.d_xyz.to_value(u.m / u.s**2), expected, atol=2e-12, rtol=0
    )
    np.testing.assert_allclose(
        model.gravitational_potential(sites).value, v.sum(axis=1), atol=2e-7, rtol=0
    )
