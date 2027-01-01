import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models._monthly_points import _compare_monthly_points


@pytest.fixture
def inputs():
    kw = dict(
        latitudes=[0, 60] * u.deg,
        longitudes=[0, 90, 180, 270, 360] * u.deg,
        latitude=[0, 30, 30, 0] * u.deg,
        longitude=[0, 315, -45, 90] * u.deg,
        ids=("node", "seam-one", "seam-two", "corner"),
        registration="node",
        periodic=True,
        coefficient_unit=u.m,
        unit=u.cm,
        block_size=2,
    )
    x = np.array([1, -1, 1, -1, 1])
    # Exact hand-built node values for P22=sqrt(15)/2 cos²(phi).
    z = 5 + np.sqrt(15) / 2 * np.array([1, 0.25])[:, None] * x
    h = Harmonics([5, 0, 0, 0, 0, 1], [0] * 6)
    mask = np.zeros((2, 5), bool)
    return kw, h, z * u.m, mask


def test_constant_tesseral_and_moving_corner(inputs):
    kw, h, z, mask = inputs
    hole = mask.copy()
    hole[1, 3] = True
    moved = mask.copy()
    moved[0, 1] = True
    constant = Harmonics([5], [0])
    clear = [False] * 4
    rows = [
        ("constant", constant, clear, np.full((2, 5), 5) * u.m, mask),
        ("tesseral", h, clear, z, mask),
        ("gap", None, None, None, None),
        ("hole", h, clear, z, hole),
        ("moved", h, clear, z, moved),
        ("direct-only", h, clear, None, None),
        ("map-only", None, None, z, mask),
        ("direct-masked", h, [True, False, False, False], z, mask),
    ]
    out = list(_compare_monthly_points(rows, **kw))
    assert [r.month for r in out] == [r[0] for r in rows]
    assert all(r.ids == kw["ids"] for r in out)
    np.testing.assert_allclose(out[0].residual.m_as(u.cm), 0, atol=2e-12, rtol=0)
    # At mid-cell longitude cos(630 degrees)=cos(-90)=0, both
    # interpolation and direct yield 5. At exact nodes they agree.
    expected = 100 * (5 + np.sqrt(15) / 2 * np.array([1, 0, 0, -1]))
    np.testing.assert_allclose(out[1].direct.m_as(u.cm), expected, atol=2e-12, rtol=0)
    np.testing.assert_allclose(
        out[1].interpolated.m_as(u.cm), expected, atol=2e-12, rtol=0
    )
    np.testing.assert_allclose(out[1].residual.m_as(u.cm), 0, atol=2e-12, rtol=0)
    assert out[2].direct is out[2].interpolated is out[2].residual is None
    assert out[3].interpolated_mask.tolist() == [False, True, True, False]
    assert out[4].interpolated_mask.tolist() == [False, False, False, True]
    assert np.isnan(out[3].residual.magnitude[1:3]).all()
    assert np.isfinite(out[3].direct.magnitude).all()
    assert out[5].interpolated is out[5].residual is None
    assert out[6].direct is out[6].residual is None
    assert out[7].residual_mask.tolist() == [True, False, False, False]


def test_nonzero_residual_sign_and_bad_seam(inputs):
    kw, h, z, mask = inputs
    kw = kw | {"latitude": [30] * u.deg, "longitude": [0] * u.deg, "ids": ("p",)}
    row = ("tesseral", h, [False], z, mask)
    out = list(_compare_monthly_points([row], **kw))[0]
    direct = 100 * (5 + np.sqrt(15) / 2 * 0.75)
    interp = 100 * (5 + np.sqrt(15) / 2 * 0.625)
    assert out.direct.m_as(u.cm)[0] == pytest.approx(direct, abs=2e-12, rel=0)
    assert out.interpolated.m_as(u.cm)[0] == pytest.approx(interp, abs=2e-12, rel=0)
    assert out.residual.m_as(u.cm)[0] == pytest.approx(
        interp - direct, abs=2e-12, rel=0
    )
    bad = z.magnitude.copy()
    bad[0, -1] += 1
    with pytest.raises(ValueError, match="seam"):
        list(_compare_monthly_points([("bad", h, [False], bad * u.m, mask)], **kw))
    with pytest.raises(ValueError, match="Duplicate month"):
        list(_compare_monthly_points([row, row], **kw))
    with pytest.raises(ValueError, match="Gap month"):
        list(_compare_monthly_points([("bad", None, [False], None, None)], **kw))

    with pytest.raises(ValueError, match="month label"):
        list(_compare_monthly_points([((2024, 13), None, None, None, None)], **kw))
