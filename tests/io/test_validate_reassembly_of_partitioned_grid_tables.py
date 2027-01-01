import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.geometry import Ellipsoid
from thegeodesy.metrology import Quantity
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch
from thegeodesy.referencing.heights import Height, VerticalReference

from pygeoid.io._grid_axes import _grid_axes
from pygeoid.io._grid_nodes import _grid_nodes
from pygeoid.io._grid_reassembly import _reassemble_grid
from pygeoid.io._grid_results import _grid_results
from pygeoid.io._grid_snapshot import _grid_metadata
from pygeoid.models import GravityModel


def _fixture():
    axes = _grid_axes(
        0,
        360,
        -30,
        30,
        180,
        60,
        latitude_order="descending",
        endpoint="inclusive",
        seam="keep",
        wrap="none",
        max_nodes=6,
    )
    ell = Ellipsoid("sphere", "X", 2 * u.m, 0)
    model = GravityModel(
        name="X",
        body="X",
        frame="F",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics([1], [0]),
        tide_system="zero-tide",
    )
    mask = np.array([[False, True, False], [False, False, False]])
    h = np.arange(6).reshape(2, 3) * u.m
    meta = _grid_metadata(
        axes,
        height=Height(h.ravel(), VerticalReference("ellipsoidal", "sphere", None)),
        mask=mask,
        model=model,
        ellipsoid=ell,
        frame="F",
        epoch=Epoch(2451545, scale="tt"),
        datum_evidence="synthetic",
        quantities={"v": u.m},
    )
    blocks = list(_grid_nodes(axes, h, block_size=2, mask=mask))
    cols = [
        {
            "v": ObservationVector(
                tuple(map(str, b["ids"])), Quantity.exact((2 * b["ids"]) * u.m)
            )
        }
        for b in blocks
    ]
    rows = list(_grid_results(blocks, cols, quantities={"v": u.m}))
    return meta, rows


def test_reordered_fragments_and_masked_grid():
    meta, rows = _fixture()
    out = _reassemble_grid(
        ((meta, rows[4:]), (meta, rows[:2]), (meta, rows[2:4])), expected_metadata=meta
    )["v"]
    assert out.ids == tuple(map(str, range(6)))
    assert tuple(out.mask) == (False, True, False, False, False, False)
    data = out.values.nominal.m_as(u.m)
    np.testing.assert_array_equal(data[[0, 2, 3, 4, 5]], [0, 4, 6, 8, 10])


@pytest.mark.parametrize(
    "defect",
    ["duplicate", "missing", "unit", "orientation", "hole", "metadata", "seam"],
)
def test_refuse_inconsistent_fragments(defect):
    meta, rows = _fixture()
    fragment_meta = meta
    if defect == "duplicate":
        rows.append(rows[0])
    elif defect == "missing":
        rows.pop(1)
    elif defect == "unit":
        rows[0] = (rows[0][0], (0 * u.cm,))
    elif defect == "orientation":
        rows[0] = (dict(rows[0][0], latitude=-30 * u.deg), rows[0][1])
    elif defect == "hole":
        rows[0] = (rows[0][0], (None,))
    elif defect == "metadata":
        fragment_meta = dict(meta, frame="other")
    else:
        rows[2] = (dict(rows[2][0], physical_id=2), rows[2][1])
    with pytest.raises(ValueError):
        _reassemble_grid([(fragment_meta, rows)], expected_metadata=meta)


@pytest.mark.parametrize("raw", [np.complex128(1 + 5j), np.array(True)])
def test_reject_non_real_fragment_scalars(raw):
    meta, rows = _fixture()
    rows[0] = (rows[0][0], (u.Quantity(raw, u.m),))
    with pytest.raises(ValueError, match="scalar result"):
        _reassemble_grid([(meta, rows)], expected_metadata=meta)


def test_require_explicit_coordinate_units_and_integral_physical_identity():
    meta, rows = _fixture()
    node, values = rows[0]
    for change in (
        {"longitude": 0 * u.dimensionless},
        {"physical_id": False},
        {"height": [0] * u.m},
    ):
        rows[0] = (node | change, values)
        with pytest.raises(ValueError):
            _reassemble_grid([(meta, rows)], expected_metadata=meta)
