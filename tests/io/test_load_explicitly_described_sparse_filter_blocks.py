import json
from hashlib import sha256

import numpy as np
import pytest

from pygeoid.io._filter_matrix import _load_filter_matrix
from pygeoid.models._operator_support import _operator_support


@pytest.fixture
def table():
    return {
        "format": "labelled-sparse-v1",
        "release": "synthetic-R1",
        "normalisation": "fully_normalized",
        "band": [1, 2],
        "input_keys": [["S", 2, 1], ["C", 1, 0], ["C", 2, 0]],
        "output_keys": [["C", 2, 1], ["S", 1, 1], ["C", 1, 0]],
        "entries": [
            [["C", 2, 1], ["S", 2, 1], -2],
            [["C", 1, 0], ["C", 2, 0], 3],
            [["C", 1, 0], ["C", 1, 0], 0],
            [["C", 2, 1], ["C", 1, 0], 5],
        ],
    }


def _load(tmp_path, table, **kwargs):
    path = tmp_path / "weights.json"
    raw = json.dumps(table).encode() if not isinstance(table, bytes) else table
    path.write_bytes(raw)
    return _load_filter_matrix(
        path, **(dict(digest=sha256(raw).hexdigest(), release="synthetic-R1") | kwargs)
    )


def test_label_order_support_and_pin(tmp_path, table):
    result = _load(tmp_path, table)
    assert result.input_order == (("C", 1, 0), ("C", 2, 0), ("S", 2, 1))
    assert result.output_order == (("C", 1, 0), ("S", 1, 1), ("C", 2, 1))
    assert result.band == (1, 2) and result.release == "synthetic-R1"
    assert result.source == sha256((tmp_path / "weights.json").read_bytes()).hexdigest()
    # Hand-computed: output C10 = 3*C20; S11 = 0; C21 = 5*C10 - 2*S21.
    assert result.matrix.nnz == 4  # stored zero preserved
    np.testing.assert_array_equal(result.matrix @ [2.0, 7.0, 3.0], [21.0, 0.0, 4.0])
    np.testing.assert_array_equal(result.matrix.T @ [3.0, 5.0, 7.0], [35.0, 9.0, -14.0])
    support = _operator_support(
        result.matrix,
        input_order=result.input_order,
        output_order=result.output_order,
        available=[True, False, True],
        requested=result.output_order,
    )
    assert support.unavailable == ((("C", 2, 0),), (), ())
    assert support.required == ((("C", 2, 0),), (), (("C", 1, 0), ("S", 2, 1)))
    # Source order is irrelevant to the canonical coefficient ordering.
    reordered = dict(table)
    for field in ("input_keys", "output_keys", "entries"):
        reordered[field] = table[field][::-1]
    other = _load(tmp_path, reordered)
    np.testing.assert_array_equal(other.matrix.toarray(), result.matrix.toarray())
    assert other.source != result.source
    with pytest.raises(ValueError, match="digest"):
        _load(tmp_path, reordered, digest=result.source)
    with pytest.raises(ValueError, match="release"):
        _load(tmp_path, table, release="other")


def test_rectangular_empty_and_tiny_entries(tmp_path, table):
    table["output_keys"] = [["C", 2, 1]]
    table["entries"] = []
    empty = _load(tmp_path, table)
    assert empty.matrix.shape == (1, 3) and empty.matrix.nnz == 0
    table["entries"] = [[["C", 2, 1], ["S", 2, 1], 1e-300]]
    result = _load(tmp_path, table)
    assert result.matrix[0, 2] == 1e-300


@pytest.mark.parametrize(
    "change",
    [
        {"input_keys": [["C", 1, 0], ["C", 1, 0]]},
        {"output_keys": [["S", 2, 0]]},
        {"input_keys": [["C", 1, 1.0]]},
        {"band": [2, 1]},
        {"band": [0, True]},
        {"normalisation": "unnormalized"},
        {"entries": [[0, 1, 2]]},
        {"entries": [[["C", 2, 1], ["C", 1, 1], 2]]},
        {"entries": [[["C", 2, 1], ["S", 2, 1], float("inf")]]},
        {"entries": [[["C", 2, 1], ["S", 2, 1], True]]},
        {"entries": [[["C", 2, 1], ["S", 2, 1], "2"]]},
    ],
)
def test_invalid_labels_and_weights(tmp_path, table, change):
    with pytest.raises(ValueError):
        _load(tmp_path, table | change)


def test_duplicate_coordinate_and_json_field(tmp_path, table):
    table["entries"].append(table["entries"][2])
    with pytest.raises(ValueError, match="Duplicate sparse coordinate"):
        _load(tmp_path, table)
    raw = json.dumps(table).encode()
    with pytest.raises(ValueError, match="Duplicate filter table field"):
        _load(tmp_path, raw[:-1] + b', "release": "synthetic-R1"}')


def test_nonzero_underflow_and_overflow(tmp_path, table):
    table["entries"] = [[["C", 2, 1], ["S", 2, 1], 1.2345]]
    raw = json.dumps(table).encode()
    for token in (b"1e-400", b"1e400"):
        with pytest.raises(ValueError, match="binary64"):
            _load(tmp_path, raw.replace(b"1.2345", token))


def test_small_square_operator_uses_existing_harmonic_convention(tmp_path, table):
    from thegeodesy import u
    from thegeodesy.numerics import Harmonics

    from pygeoid.models import GravityModel
    from pygeoid.models._filter_operator import _harmonic_operator

    # Complete degree-one support; source permutations differ on both axes.
    keys = [["C", 0, 0], ["C", 1, 0], ["C", 1, 1], ["S", 1, 1]]
    table.update(
        band=[0, 1],
        input_keys=keys[::-1],
        output_keys=[keys[2], keys[0], keys[3], keys[1]],
        entries=[[k, k, 1] for k in keys] + [[keys[3], keys[0], -2]],
    )
    op = _load(tmp_path, table)
    assert op.input_order == op.output_order
    h = Harmonics([1.0, 2.0, 3.0], [0.0, 0.0, 4.0])
    model = GravityModel(
        name="synthetic",
        body="Earth",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        tide_system=None,
        coefficients=h,
    )
    output, modes, identity = _harmonic_operator(
        model,
        op.matrix.toarray(),  # only for this existing small, bounded operator
        ordering=op.input_order,
        source=op.source,
        prior_filter=None,
        modes={"shared": h},
        complete=True,
    )
    np.testing.assert_array_equal(output.coefficients.cosine, [1, 2, 3])
    np.testing.assert_array_equal(output.coefficients.sine, [0, 0, 2])
    np.testing.assert_array_equal(modes["shared"].sine, [0, 0, 2])
    assert identity == op.source
