from datetime import datetime, timedelta

import numpy as np
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.estimation._glacial_modes import _glacial_modes
from pygeoid.models import GravityModel
from pygeoid.models._glacial_trend import _glacial_trend
from pygeoid.models._monthly_mean import _monthly_mean


def test_shared_rate():
    import pytest

    origin = datetime(2020, 1, 1)
    epochs = {
        "a": origin,
        "gap": None,
        "b": origin + timedelta(days=40),
        "outside": origin + timedelta(days=70),
    }
    replacements = dict(a="C20-A", gap=None, b="C20-B", outside="C20-C")
    m = GravityModel(
        name="M",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=1 * u.m**3 / u.s**2,
        radius=1 * u.m,
        coefficients=Harmonics([0] * 6, [0] * 6),
    )
    rows = [("a", m, 1), ("gap", None, 0), ("b", m, 3), ("outside", m, 0)]
    mean = _monthly_mean(rows, gap_policy="skip", include_outside=True)
    c = np.array([0.01, 0, 0, 0.02, 0, 0]) / u.day
    s = np.zeros(6) / u.day
    window = (origin, origin + timedelta(days=100))
    kw = dict(origin=origin, window=window, source="rate", replacement_ids=replacements)
    result = _glacial_modes(mean, epochs, c, s, **kw)
    shifted = _glacial_modes(
        mean, epochs, c, s, **(kw | {"origin": origin - timedelta(days=1000)})
    )
    # Reference elapsed time is 30 days. Signed correction response -rate*t.
    assert result.source == "rate"
    np.testing.assert_allclose(result.reference.cosine, -30 * c.magnitude, rtol=2e-15)
    assert result.residual[1] == ("gap", None, None)
    active = [0, 2, 3]
    expected = np.array([30, -10, -40])[:, None] * c.magnitude
    for i, row in enumerate(active):
        name, replacement, h = result.residual[row]
        assert replacement == replacements[name]
        np.testing.assert_allclose(h.cosine, expected[i], rtol=2e-15)
        np.testing.assert_array_equal(h.cosine, shifted.residual[row][2].cosine)
    # Finite perturbation of the existing nominal correction, followed by
    # the original monthly mean: perturb the SAME source at every epoch.
    eps = 0.001
    corrected = []
    for key, model, weight in rows:
        if model is not None:
            model, _, _ = _glacial_trend(
                model,
                eps * c,
                eps * s,
                epoch=epochs[key],
                reference=origin,
                window=window,
                year_days=365.25,
                frame=m.frame,
                body=m.body,
                gm=m.gm,
                radius=m.radius,
                tide_system=m.tide_system,
                identity="rate",
                prior=(),
            )
        corrected.append((key, model, weight))
    perturbed = _monthly_mean(corrected, gap_policy="skip", include_outside=True)
    for i, row in enumerate(active):
        np.testing.assert_allclose(
            perturbed[3][row][1].coefficients.cosine / eps,
            expected[i],
            rtol=2e-15,
            atol=0,
        )
    # The same source column implies rank-one cross-month covariance.
    col = np.array([result.residual[i][2].cosine[3] for i in active])
    np.testing.assert_allclose(
        np.outer(col, col), np.outer(expected[:, 3], expected[:, 3]), rtol=2e-15
    )
    assert col[0] * col[1] < 0
    with pytest.raises(ValueError):
        _glacial_modes(mean, epochs | {"gap": origin}, c, s, **kw)
    with pytest.raises(ValueError):
        _glacial_modes(mean, epochs | {"b": window[1]}, c, s, **kw)

    masked = np.ma.array(mean[1], mask=[False, True, False])
    with pytest.raises(ValueError, match="weights"):
        _glacial_modes((mean[0], masked, *mean[2:]), epochs, c, s, **kw)

    # Replacing C20 after subtracting the glacial rate overwrites that
    # coefficient's response. Other coefficients retain their sensitivity.
    reverse = _glacial_modes(mean, epochs, c, s, order=("glacial", "c20"), **kw)
    assert reverse.reference.cosine[3] == 0
    assert reverse.order == ("glacial", "c20")
    for row in active:
        for changed, default in (
            (reverse.raw, result.raw),
            (reverse.residual, result.residual),
        ):
            assert changed[row][2].cosine[3] == 0
            assert changed[row][2].cosine[0] == default[row][2].cosine[0]
    assert c.magnitude[3] == 0.02
    with pytest.raises(ValueError, match="replacement"):
        _glacial_modes(
            mean,
            epochs,
            c,
            s,
            order=("glacial", "c20"),
            **(kw | {"replacement_ids": replacements | {"a": None}}),
        )
