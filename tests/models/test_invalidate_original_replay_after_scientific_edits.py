from dataclasses import replace

import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models import GravityModel, ModelSource
from pygeoid.models._edit_history import _edit_history


def model():
    return GravityModel(
        name="X",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics([1, 2, 3], [0, 0, 4]),
        errors={
            "formal": Harmonics([1, 2, 3], [0, 0, 4]),
            "calibrated": Harmonics([2, 4, 6], [0, 0, 8]),
        },
        source=ModelSource(
            "original", "a" * 64, notes=("Fully normalised (declared)",)
        ),
    )


def test_identity_and_exact_scientific_changes():
    m = model()
    assert _edit_history(m, m.with_reference(gm=m.gm, radius=m.radius)).eligible
    assert _edit_history(m, m.select(min_degree=0, max_degree=1)).eligible
    for altered, reason in (
        (m.select(max_degree=0), "degree support"),
        (m.with_reference(gm=8 * u.m**3 / u.s**2, radius=m.radius), "gm"),
        (m.with_reference(gm=m.gm, radius=3 * u.m), "radius"),
        (replace(m, tide_system="tide-free"), "tide_system"),
        (replace(m, errors={"formal": m.errors["formal"]}), "calibrated errors"),
        (replace(m, errors={"calibrated": m.errors["calibrated"]}), "formal errors"),
        (replace(m, coefficients=Harmonics([1, 2, 3], [0, 0, 5])), "coefficients"),
        (
            replace(
                m,
                source=replace(
                    m.source,
                    notes=(
                        "Unnormalised (declared); converted to "
                        "fully normalised, phase-free",
                    ),
                ),
            ),
            "source normalisation",
        ),
    ):
        r = _edit_history(m, altered)
        assert not r.eligible and reason in r.reasons
    assert not _edit_history(m, m, current_normalisation="unnormalised").eligible


def test_missing_source_and_unknown_norm():
    m = model()
    assert not _edit_history(m, replace(m, source=None)).eligible
    unknown = replace(m, source=replace(m.source, notes=()))
    assert not _edit_history(unknown, unknown).eligible
    assert _edit_history(
        unknown,
        unknown,
        original_normalisation="declared",
        current_normalisation="declared",
    ).eligible
    with pytest.raises(TypeError):
        _edit_history(m, None)
