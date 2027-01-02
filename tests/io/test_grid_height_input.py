from uuid import UUID

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.metrology import Quantity, Source

from pygeoid.io._grid_height_input import _grid_height_input
from pygeoid.io._grid_request import GridRequest


def _seam_request(**options):
    return GridRequest(
        **(
            dict(
                west=0,
                east=360,
                south=-1,
                north=1,
                step=(180, 2),
                latitude_order="descending",
                wrap="minus180",
                seam="keep",
            )
            | options
        )
    )


def test_retain_wrapped_seam_and_declared_order():
    request = _seam_request()
    table = [
        (4, 1.5 * u.km),
        ("2", 200 * u.cm),
        (0, 0 * u.m),
        (3, -3 * u.m),
        (5, 50 * u.m),
        (1, -1 * u.m),
    ]
    aligned = _grid_height_input(request, iter(table))
    assert aligned.request is request
    assert aligned.samples.ids == tuple(map(str, range(6)))
    # Independent row-major identities: row 0 at 1° N, row 1 at 1° S;
    # longitude labels [0,-180,0] at unwrapped [0,180,360]. The first and
    # terminal seam heights intentionally differ and must remain separate.
    expected = [[0, -1, 2], [-3, 1500, 50]]
    np.testing.assert_array_equal(aligned.height.m_as(u.m), expected)
    assert aligned.height.units == u.m and aligned.shape == (2, 3)
    assert not aligned.mask.any()
    blocks = list(request.blocks(aligned.height, block_size=4, mask=aligned.mask))
    for field, expected_col in (
        ("ids", [0, 1, 2, 3, 4, 5]),
        ("physical_id", [0, 1, 0, 3, 4, 3]),
    ):
        np.testing.assert_array_equal(
            np.concatenate([b[field] for b in blocks]), expected_col
        )
    for field, expected_col in (
        ("latitude", [1, 1, 1, -1, -1, -1]),
        ("longitude", [0, -180, 0, 0, -180, 0]),
        ("unwrapped", [0, 180, 360, 0, 180, 360]),
        ("height", [0, -1, 2, -3, 1500, 50]),
    ):
        unit = u.m if field == "height" else u.deg
        np.testing.assert_array_equal(
            np.concatenate([b[field].m_as(unit) for b in blocks]), expected_col
        )
    # Returned array views are detached from the measured evidence.
    heights, flags = aligned.height, aligned.mask
    heights.magnitude[:] = 99
    flags[:] = True
    np.testing.assert_array_equal(aligned.height.m_as(u.m), expected)
    assert not aligned.mask.any()


def test_explicit_missing_nodes_and_signed_responses():
    request = _seam_request()
    known = Source("common", True, UUID(int=1))
    unknown = Source("unknown", False, UUID(int=2))
    heights = Quantity.from_responses(
        [40, 20, 0, -10, 50] * u.cm,
        {known: [[2], [-3], [4], [5], [0]], unknown: [[0], [1], [0], [0], [-2]]},
    )
    rows = ObservationVector(
        ("4", "2", "0", "1", "5"), heights, [False, True, False, False, False]
    )
    mask = np.array([[False, False, True], [True, False, False]])
    aligned = _grid_height_input(request, rows, mask=mask)
    # Node 2's masked numeric payload remains, node 3 was never supplied.
    # It gets a masked zero placeholder, unlike observed zero at node 0.
    np.testing.assert_array_equal(
        aligned.height.m_as(u.m), [[0, -0.1, 0.2], [0, 0.4, 0.5]]
    )
    np.testing.assert_array_equal(aligned.mask, mask)
    responses = aligned.samples.values.responses
    np.testing.assert_allclose(
        responses[known].toarray()[:, 0],
        [0.04, 0.05, -0.03, 0, 0.02, 0],
        rtol=0,
        atol=1e-17,
    )
    np.testing.assert_allclose(
        responses[unknown].toarray()[:, 0],
        [0, 0, 0.01, 0, 0, -0.02],
        rtol=0,
        atol=1e-17,
    )
    # The scalar table path retains shared response identities as well.
    scalar = _grid_height_input(
        request, [(key, rows.values[i]) for i, key in enumerate(rows.ids)], mask=mask
    )
    np.testing.assert_array_equal(scalar.height.m_as(u.m), aligned.height.m_as(u.m))
    for source in (known, unknown):
        np.testing.assert_array_equal(
            scalar.samples.values.responses[source].toarray(),
            responses[source].toarray(),
        )
    # Caller mask copied, input observations unchanged.
    mask[:] = False
    assert aligned.mask[0, 2] and aligned.mask[1, 0]
    assert rows.ids == ("4", "2", "0", "1", "5") and rows.mask[1]
    with pytest.raises(ValueError, match="Missing active"):
        _grid_height_input(request, rows, mask=[[False] * 3, [True, False, False]])
    with pytest.raises(ValueError, match="Missing active"):
        _grid_height_input(request, rows, mask=[[False, False, True], [False] * 3])
    all_missing = _grid_height_input(request, (), mask=np.ones((2, 3), bool))
    assert all_missing.mask.all() and not all_missing.height.magnitude.any()


def test_reject_collapsed_seam_and_bad_id_or_height():
    request = _seam_request(south=0, north=0)
    # Physical ID 0 represents both seam copies, but evaluation IDs 0 and
    # 2 are distinct. Neither omitting nor duplicating a physical ID works.
    with pytest.raises(ValueError, match="Missing active"):
        _grid_height_input(request, [(0, 1 * u.m), (1, 2 * u.m)])
    with pytest.raises(ValueError, match="Duplicate"):
        _grid_height_input(request, [(0, 1 * u.m), (1, 2 * u.m), ("0", 3 * u.m)])
    for invalid in [True, np.bool_(False), -1, 3, "02", 2.0, (0, 2)]:
        with pytest.raises(ValueError, match="grid evaluation ID"):
            _grid_height_input(
                request, [(0, 1 * u.m), (1, 2 * u.m), (invalid, 3 * u.m)]
            )
    for invalid in [
        np.nan * u.m,
        np.inf * u.m,
        np.array([1]) * u.m,
        (1 + 2j) * u.m,
        u.Quantity(np.array(True), u.m),
        u.Quantity(np.ma.array(1, mask=True), u.m),
    ]:
        with pytest.raises((TypeError, ValueError)):
            _grid_height_input(request, [(0, 1 * u.m), (1, 2 * u.m), (2, invalid)])
    for invalid in [2, 1 * u.s]:
        with pytest.raises((TypeError, ValueError)):
            _grid_height_input(request, [(0, 1 * u.m), (1, 2 * u.m), (2, invalid)])
    for invalid in [
        [True, False, False],
        [[0, 0, 0]],
        np.ma.array([[False] * 3], mask=False),
    ]:
        with pytest.raises(ValueError):
            _grid_height_input(
                request, [(0, 1 * u.m), (1, 2 * u.m), (2, 3 * u.m)], mask=invalid
            )
    with pytest.raises((TypeError, ValueError)):
        _grid_height_input(request, [1 * u.m, 2 * u.m, 3 * u.m])


def test_centre_and_dropped_seam_are_not_extended():
    request = GridRequest(
        west=170,
        east=-170,
        south=-2,
        north=2,
        step=(10, 2),
        latitude_order="ascending",
        wrap="minus180",
        registration="centre",
        seam="drop",
    )
    aligned = _grid_height_input(
        request, [(3, 4 * u.m), (2, 3 * u.m), (1, 2 * u.m), (0, 1 * u.m)]
    )
    np.testing.assert_array_equal(aligned.height.m_as(u.m), [[1, 2], [3, 4]])
    assert request.longitude.tolist() == [175, -175]
    assert request.latitude.tolist() == [-1, 1]
    with pytest.raises(ValueError, match="Unknown"):
        _grid_height_input(request, [(0, 0 * u.m), (4, 0 * u.m)])
