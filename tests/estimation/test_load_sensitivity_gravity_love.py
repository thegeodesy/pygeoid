import numpy as np
import pytest
from thegeodesy import earth, u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.metrology import Quantity, Source

from pygeoid.estimation._water_responses import _water_responses


def test_inverse_load_shared_source_and_site_finite_difference():
    common = Source("gravity and Love", True)
    other = Source("sine only", True)
    c = np.array([0.0, 2.0, 3.0])
    s = np.array([0.0, 0.0, 4.0])
    k = np.array([-1.0, -0.5])
    dc = np.array([0.0, 0.2, 0.3])
    ds = np.array([0.0, 0.0, 0.4])
    dk = np.array([0.0, 0.05])
    cq = Quantity.from_responses(c * u.dimensionless, {common: dc[:, None]})
    sq = Quantity.from_responses(s * u.dimensionless, {other: ds[:, None]})
    kq = Quantity.from_responses(k * u.dimensionless, {common: dk[:, None]})
    kw = dict(
        sphere=Ellipsoid("sphere", "Earth", 200 * u.cm, 0),
        mean_density=0.003 * u.g / u.cm**3,
        density=0.001 * u.g / u.cm**3,
        frame="CE",
        normalisation="4pi",
        degree_zero="exclude",
        degree_one="include",
        observed_degrees=[True, True],
        ids=("north", "east", "masked"),
        mask=[False, False, True],
        block_size=1,
    )
    args = ([90, 0, 0] * u.deg, [0, 90, 0] * u.deg)
    if not hasattr(earth, "surface_load_coefficient_responses"):
        with pytest.raises(NotImplementedError, match="0.0.22"):
            _water_responses(cq, sq, kq, *args, **kw)
        return
    r = _water_responses(cq, sq, kq, *args, **kw)
    assert r.coefficients.observed_degrees.tolist() == [False, True]
    assert r.ids == kw["ids"] and r.active_ids == ("north", "east")
    assert r.mask.tolist() == kw["mask"] and r.sphere is kw["sphere"]
    # For radius=2, density ratio=3, n=1, k=-0.5, inversion factor 12 m.
    assert r.heights.nominal.units == u.m
    np.testing.assert_allclose(
        r.coefficients.cosine.nominal.m_as(u.m), 12 * c, rtol=2e-15
    )
    np.testing.assert_allclose(
        r.coefficients.sine.nominal.m_as(u.m), 12 * s, rtol=2e-15
    )
    # Common gravity and Love terms cancel exactly in cosine; Love and
    # independent sine error remain in the sine coefficient.
    np.testing.assert_allclose(
        r.coefficients.cosine.responses[common].toarray().ravel(), [0, 0, 0], atol=1e-14
    )
    np.testing.assert_allclose(
        r.coefficients.sine.responses[common].toarray().ravel(),
        [0, 0, -4.8],
        atol=1e-14,
    )

    def solve(eps, source):
        cc, ss, kk = (
            (c + eps * dc, s, k + eps * dk)
            if source == common
            else (c, s + eps * ds, k)
        )
        return _water_responses(
            cc * u.dimensionless, ss * u.dimensionless, kk, *args, **kw
        )

    step = 1e-4
    for source in (common, other):
        plus, minus = solve(step, source), solve(-step, source)
        expected = (
            plus.heights.nominal.m_as(u.m) - minus.heights.nominal.m_as(u.m)
        ) / (2 * step)
        np.testing.assert_allclose(
            r.heights.responses[source].toarray().ravel(),
            expected,
            rtol=2e-9,
            atol=2e-9,
        )
    np.testing.assert_allclose(
        r.heights.responses[common].toarray().ravel(),
        [0, -4.8 * np.sqrt(3)],
        atol=1e-13,
    )
    np.testing.assert_allclose(
        r.heights.responses[other].toarray().ravel(), [0, 4.8 * np.sqrt(3)], atol=1e-13
    )
    with pytest.raises(ValueError, match="Noninvertible"):
        _water_responses(cq, sq, [-1, -1], *args, **kw)
    with pytest.raises(ValueError):
        _water_responses(cq, sq, kq, *args, **(kw | {"degree_one": "exclude"}))
    with pytest.raises(ValueError):
        _water_responses(
            cq,
            sq,
            kq,
            *args,
            **(kw | {"sphere": Ellipsoid("oblate", "Earth", 2 * u.m, 0.1)}),
        )
    assert (
        _water_responses(cq, sq, kq, *args, **(kw | {"mask": [True] * 3})).heights
        is None
    )
