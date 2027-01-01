from dataclasses import replace

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models import GravityModel
from pygeoid.models._filter_history import _filter_sequence


@pytest.fixture
def control():
    model = GravityModel(
        name="M",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics([1, 2, 3], [0, 0, 4]),
    )
    keys = (("C", 0, 0), ("S", 1, 1), ("C", 1, 0), ("C", 1, 1))
    matrix = [[1, 2, 0, 0], [0, 1, -1, 0], [0, 0, 2, 0], [3, 0, 0, 1]]
    kw = dict(
        centre="CSR",
        release="RL06",
        degree=60,
        identity="supplied-control",
        expected_identity="supplied-control",
        operator_ordering=keys,
        complete=True,
    )
    metadata = dict(
        centre="CSR",
        release="RL06",
        degree=60,
        product="raw",
        prior=(),
        ordering=keys,
        modes={"shared": Harmonics([-1, 2, -3], [0, 0, -4])},
    )
    return model, matrix, kw, metadata


def test_nonsymmetric_month_sequence(control):
    m, matrix, kw, md = control
    other = replace(m, coefficients=Harmonics([2, 3, 4], [0, 0, 5]))
    rows = [("a", m, md), ("b", None, None), ("c", other, md)]
    result = _filter_sequence(rows, matrix, **kw)
    assert tuple(r.label for r in result) == ("a", "b", "c")
    assert result[1].model is None and result[1].metadata is None
    # Ordered vector [C00,S11,C10,C11]=[1,4,2,3]; result [9,2,4,6].
    np.testing.assert_array_equal(result[0].model.coefficients.cosine, [9, 4, 6])
    np.testing.assert_array_equal(result[0].model.coefficients.sine, [0, 0, 2])
    np.testing.assert_array_equal(result[2].model.coefficients.cosine, [12, 6, 10])
    np.testing.assert_array_equal(result[2].model.coefficients.sine, [0, 0, 2])
    # Signed mode [-1,-4,2,-3] -> [-9,-6,4,-6], not an absolute sigma.
    for row in (result[0], result[2]):
        mode = row.metadata["modes"]["shared"]
        np.testing.assert_array_equal(mode.cosine, [-9, 4, -6])
        np.testing.assert_array_equal(mode.sine, [0, 0, -6])
        assert row.metadata["prior"] == ("supplied-control",)
        assert (
            row.metadata["product"] == "raw"
            and row.metadata["ordering"] == md["ordering"]
        )
    assert md["prior"] == ()
    with pytest.raises(ValueError, match="Already filtered"):
        _filter_sequence(result, matrix, **kw)


def test_reconcile_before_apply(control):
    m, matrix, kw, md = control
    for change in (
        {"release": "RL05"},
        {"centre": "GFZ"},
        {"degree": 96},
        {"ordering": md["ordering"][::-1]},
        {"prior": ("previous",)},
        {"modes": {"bad": Harmonics([1], [0])}},
    ):
        with pytest.raises(ValueError):
            _filter_sequence([("a", m, md), ("b", m, md | change)], matrix, **kw)
    with pytest.raises(ValueError, match="degree support"):
        _filter_sequence(
            [("a", m, md), ("b", m.select(min_degree=1), md)], matrix, **kw
        )
    with pytest.raises(ValueError, match="Repeated|repeated"):
        _filter_sequence([("a", m, md), ("a", None, None)], matrix, **kw)


def test_preserve_declared_prefiltered_without_matrix(control):
    m, _, kw, md = control
    # This represents existing declared product history, not a synthetic
    # substitute for any named filter. No matrix is provided or applied.
    kw = kw | {"identity": "pinned-existing", "expected_identity": "pinned-existing"}
    md = md | {"product": "DDK1", "prior": ("pinned-existing",)}
    out = _filter_sequence([("a", m, md)], None, **kw)[0]
    assert out.model is m and out.metadata == md
    with pytest.raises(ValueError, match="prefiltered"):
        _filter_sequence([("a", m, md | {"prior": ("different",)})], None, **kw)


def test_dated_filter_input(control):
    m, matrix, kw, md = control
    rows = [((2024, 1), m, md), ((2024, 2), None, None)]
    filtered = _filter_sequence(rows, matrix, **kw)
    assert [x.label for x in filtered] == [(2024, 1), (2024, 2)]
    with pytest.raises(ValueError):
        _filter_sequence([((2024, 13), None, None)], matrix, **kw)


@pytest.mark.parametrize("degree", [60, 96])
def test_full_prefiltered_support_without_dense_filter(control, degree):
    m, _, kw, md = control
    keys = tuple(
        (k, n, j)
        for n in range(degree + 1)
        for j in range(n + 1)
        for k in (("C",) if j == 0 else ("C", "S"))
    )
    count = (degree + 1) * (degree + 2) // 2
    model = replace(m, coefficients=Harmonics(np.zeros(count), np.zeros(count)))
    kw.update(operator_ordering=keys, degree=degree)
    md.update(ordering=keys, degree=degree, modes={})
    filtered = md | {"product": "DDK1", "prior": (kw["identity"],)}
    assert _filter_sequence([("a", model, filtered)], None, **kw)[0].model is model
    # Large dense matrix applications stay outside the bounded operator.
    with pytest.raises(ValueError, match="small operator"):
        _filter_sequence([("a", model, md)], None, **kw)
