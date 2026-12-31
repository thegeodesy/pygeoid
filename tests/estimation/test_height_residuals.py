import numpy as np
import pytest
from thegeodesy import u

from pygeoid.estimation._height_residuals import _height_residuals


@pytest.mark.parametrize("kind", ["orthometric-geoid", "normal-quasigeoid"])
def test_residuals(kind):
    h = np.array([12.0, 14.0, 16.0, 30.0, 50.0])
    H = np.full(5, 10.0)
    pred = np.array([1.0, 1.0, 1.0, 10.0, 0.0])
    kw = dict(
        kind=kind,
        groups=["a", "a", "b", "b", "c"],
        valid=[True] * 4 + [False],
        independent=[True, True, True, False, True],
        datum_compatible=True,
    )
    r, reg, pool, regional = _height_residuals(h * u.m, H * u.m, pred * u.m, **kw)
    np.testing.assert_array_equal(r.magnitude[:3], [1, 3, 5])
    assert reg["a"]["mean"].magnitude == 2 and reg["b"]["mean"].magnitude == 5
    assert reg["c"]["count"] == 0 and pool["count"] == 3
    assert pool["mean"].magnitude == 3
    assert pooled_rms(pool) == pytest.approx(np.sqrt(35 / 3))
    assert pool["centred_rms"].magnitude == pytest.approx(np.sqrt(8 / 3))
    assert regional.magnitude == pytest.approx(np.sqrt(2 / 3))
    with pytest.raises(ValueError):
        _height_residuals(
            h * u.m, H * u.m, pred * u.m, **(kw | {"datum_compatible": False})
        )


def pooled_rms(stats):
    return stats["raw_rms"].magnitude


def test_group_identity_and_permutation():
    def summary(groups, valid, cm=(800, 100, 400)):
        return _height_residuals(
            np.array(cm) * u.cm,
            [0, 0, 0] * u.m,
            [0, 0, 0] * u.m,
            kind="orthometric-geoid",
            groups=groups,
            valid=valid,
            independent=[True] * 3,
            datum_compatible=True,
        )

    for bad in [[0, 1, np.nan], ["A", "A", " "], [1, "1", "A"]]:
        with pytest.raises(ValueError):
            summary(bad, [True] * 3)
    with pytest.raises(ValueError):
        summary(["a", "b", "a"], [False] * 3)
    r, groups, combined, centred = summary(["a", "b", "a"], [True] * 3)
    assert groups["a"]["count"] == 2 and combined["count"] == 3
    assert combined["mean"].m_as(u.m) == pytest.approx(13 / 3)
    assert centred.m_as(u.m) == pytest.approx(np.sqrt(8 / 3))
    assert np.array_equal(r.m_as(u.m), [8, 1, 4])
    _, reordered, overall, within = summary(
        ["a", "a", "b"], [True] * 3, (400, 800, 100)
    )
    assert reordered == groups and overall == combined and within == centred
