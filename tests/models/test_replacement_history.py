from dataclasses import replace

import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models import GravityModel, ModelSource
from pygeoid.models._low_degree import _replace_c20
from pygeoid.models._replacement_history import _ReplacementHistory, _ReplacementRecord

JAN, FEB, MAR = (2024, 1), (2024, 2), (2024, 3)
A = ModelSource("archive", "a" * 64, "original.gfc", ("convention",))
B = ModelSource("replacement", "b" * 64, "c20.txt", ("edition",))
C = ModelSource("replacement", "c" * 64, "c20.txt", ("edition",))


def declared(identity="a", **kwargs):
    args = dict(
        identity=identity,
        original=A,
        correction=B,
        first=JAN,
        last=FEB,
        terms=(("C", 2, 0),),
    )
    args.update(kwargs)
    return _ReplacementRecord(**args)


def test_actual_c20_marker_and_month_disjoint_replacements_commute():
    model = GravityModel(
        name="synthetic",
        body="B",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        tide_system="zero-tide",
        coefficients=Harmonics([1, 2, 3, 4, 5, 6], [0, 0, 0, 0, 0, 0]),
        source=A,
    )
    rows = []
    for month, identity, value, source in [
        (JAN, "first", -4, B),
        (FEB, "second", 0, C),
    ]:
        changed = _replace_c20(
            model,
            month=month,
            release="R",
            correction_month=month,
            correction_release="R",
            correction_source=source,
            value=value,
            errors={},
            normalisation="fully_normalized",
            tide_system=model.tide_system,
            gm=model.gm,
            radius=model.radius,
        )
        assert changed.coefficients.cosine[3] == value
        rows.append(
            _ReplacementRecord.from_c20(
                identity, A, changed.source, month=month, release="R", correction=source
            )
        )
        with pytest.raises(ValueError, match="provenance"):
            _ReplacementRecord.from_c20(
                identity, A, changed.source, month=MAR, release="R", correction=source
            )
        with pytest.raises(ValueError, match="provenance"):
            _ReplacementRecord.from_c20(
                identity,
                A,
                changed.source,
                month=month,
                release="R",
                correction=replace(source, member="wrong"),
            )
    pins = ((JAN, A), (FEB, A))
    f = _ReplacementHistory(pins, tuple(rows))
    r = _ReplacementHistory(pins, tuple(reversed(rows)))
    assert f.for_month(JAN) == r.for_month(JAN) == {("C", 2, 0): B}
    assert f.for_month(FEB) == r.for_month(FEB) == {("C", 2, 0): C}
    assert f.records != r.records


def test_disjoint_declared_terms_and_explicit_supersession():
    a = declared()
    b = declared("b", terms=(("S", 2, 1),), correction=C)
    pins = ((JAN, A), (FEB, A))
    expected = {("C", 2, 0): B, ("S", 2, 1): C}
    for rows in ((a, b), (b, a)):
        assert _ReplacementHistory(pins, rows).for_month(FEB) == expected
    with pytest.raises(ValueError, match="overlap"):
        _ReplacementHistory(pins, (a, declared("double", correction=C)))
    new = declared("double", correction=C, supersedes="a")
    history = _ReplacementHistory(pins, (a, b, new))
    assert history.for_month(JAN) == {("C", 2, 0): C, ("S", 2, 1): C}
    with pytest.raises(ValueError, match="overlap"):
        _ReplacementHistory(pins, (a, replace(new, first=FEB)))
    with pytest.raises(ValueError, match="overlap"):
        _ReplacementHistory(pins, (new,))


@pytest.mark.parametrize(
    "change",
    [
        {"last": (2024, 0)},
        {"first": MAR},
        {"terms": (("S", 2, 0),)},
        {"terms": (("C", 2, 0), ("C", 2, 0))},
        {"terms": (("C", 2, 3),)},
    ],
)
def test_invalid_record(change):
    with pytest.raises(ValueError):
        declared(**change)


def test_gap_and_pin_mismatch():
    a = declared()
    for pins in (((JAN, A),), ((JAN, A), (FEB, replace(A, member="wrong")))):
        with pytest.raises(ValueError, match="pin or calendar"):
            _ReplacementHistory(pins, (a,))
    with pytest.raises(ValueError, match="not observed"):
        _ReplacementHistory(((JAN, A), (FEB, A)), (a,)).for_month(MAR)
