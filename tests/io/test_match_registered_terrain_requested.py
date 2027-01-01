from hashlib import sha256

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.data import DatasetFile

from pygeoid.io._catalogue import Dataset
from pygeoid.io._grid_axes import _GridAxes
from pygeoid.io._grid_extent import _grid_extent
from pygeoid.io._grid_nodes import _grid_nodes
from pygeoid.io._topography_grid import _verified_topography_grid

D = 1 / 60


def raster(tmp_path, raw):
    path = tmp_path / "terrain.txt"
    path.write_bytes(raw)
    f = DatasetFile("demo", "v1", "terrain.txt", len(raw), sha256(raw).hexdigest())
    return Dataset(
        "synthetic",
        f,
        "terrain",
        "description",
        "provider",
        "citation",
        "terms",
        "digest",
        "date",
    ), path


def decode(stream):
    reference = stream.readline().decode("ascii").strip()
    values = np.loadtxt(stream, delimiter=",", ndmin=2)
    return values * u.m, values == -9999, reference


def grid(west, east, south, north, **kwargs):
    kw = dict(
        registration="centre",
        latitude_order="descending",
        endpoint="require-aligned",
        seam="drop",
        wrap="minus180",
        max_nodes=30,
        height=23 * u.m,
        block_size=2,
    )
    return _grid_extent(west, east, south, north, 0.02, 0.01, **(kw | kwargs))[2]


def sample(dataset, path, blocks, **kwargs):
    opts = dict(
        bounds=[2 * D, 0, 180 - D, 180 + D] * u.deg,
        spacing=[-D, D] * u.deg,
        registration="gridline",
        vertical_reference="geoid",
        seam="none",
        source_limit=100000,
    )
    return list(
        _verified_topography_grid(dataset, path, decode, blocks, **(opts | kwargs))
    )


def test_cross_seam_shifted_request_centres_and_descending_raster(tmp_path):
    raw = b"geoid\n0,2,4\n10,12,14\n20,22,24\n"
    ds, p = raster(tmp_path, raw)
    blocks = list(grid(179.98, -179.98, 0.005, 0.025))
    results = sample(ds, p, blocks)
    values = []
    for original, (digest, block, height, mask) in zip(blocks, results, strict=True):
        assert block is original and digest == sha256(raw).hexdigest()
        assert block["height"].magnitude.tolist() == [23, 23]
        assert not mask.any()
        assert block["physical_id"].tolist() == block["ids"].tolist()
        assert block["unwrapped"].magnitude[1] > 180
        assert block["longitude"].magnitude[1] < -179
        values.extend(height.magnitude)
    # Linear plane: fractional rows 0.8 and 1.4, columns 0.4 and 1.6.
    np.testing.assert_allclose(values, [8.8, 11.2, 14.8, 17.2], atol=2e-10, rtol=0)
    assert [i for b in blocks for i in b["ids"]] == [0, 1, 2, 3]


def test_pixel_centres_polar_extent_and_nodata(tmp_path):
    raw = b"geoid\n7,7\n8,-9999\n"
    ds, p = raster(tmp_path, raw)
    # One-arcminute pixel centres, expressed directly rather than claiming
    # that a rounded decimal-degree step is an exact arcminute.
    axes = _GridAxes(
        (0, 2 * D, 90 - 2 * D, 90),
        np.array([0.5 * D, 1.5 * D]),
        np.array([90 - 0.5 * D, 90 - 1.5 * D]),
        (0.5 * D, 1.5 * D, 90 - 1.5 * D, 90 - 0.5 * D),
    )
    blocks = list(
        _grid_nodes(axes, 23 * u.m, block_size=2, mask=[[False, True], [False, False]])
    )
    results = sample(
        ds, p, blocks, bounds=[90, 90 - 2 * D, 0, 2 * D] * u.deg, registration="pixel"
    )
    np.testing.assert_allclose(
        [results[0][2].magnitude[0], results[1][2].magnitude[0]],
        [7, 8],
        atol=1e-10,
        rtol=0,
    )
    assert results[0][3].tolist() == [False, True]
    assert results[1][3].tolist() == [False, True]
    assert np.isnan(results[1][2].magnitude[1])
    # A request at the pole itself is beyond pixel-centre support.
    pole = dict(
        latitude=[90] * u.deg,
        unwrapped=[D / 2] * u.deg,
        missing=[False],
        ids=[12],
        physical_id=[12],
    )
    assert sample(
        ds, p, [pole], bounds=[90, 90 - 2 * D, 0, 2 * D] * u.deg, registration="pixel"
    )[0][3].tolist() == [True]


def test_wrong_vertical_reference_and_equal_size_corruption(tmp_path):
    raw = b"geoid\n0,2,4\n10,12,14\n20,22,24\n"
    ds, p = raster(tmp_path, raw)
    blocks = list(grid(179.98, -179.98, 0.005, 0.025))
    with pytest.raises(ValueError, match="geoid"):
        sample(ds, p, blocks, vertical_reference="ellipsoid")
    p.write_bytes(raw.replace(b"0,2,4", b"1,2,4"))
    with pytest.raises(ValueError):
        sample(ds, p, blocks)
    ds, p = raster(tmp_path, raw.replace(b"geoid", b"ellipsoid"))
    with pytest.raises(ValueError, match="Mismatched"):
        sample(ds, p, blocks)


def test_polar_gridline_and_descending_longitude(tmp_path):
    ds, p = raster(tmp_path, b"geoid\n7,7\n9,8\n")
    block = dict(
        latitude=[90, 90, 90 - D] * u.deg,
        longitude=[0, D, 0] * u.deg,
        unwrapped=[0, D, 0] * u.deg,
        ids=[1, 2, 3],
        physical_id=[1, 2, 3],
        site_ids=("pole-a", "pole-b", "site"),
        missing=[False, False, False],
    )
    identity, original, terrain, mask = sample(
        ds,
        p,
        [block],
        bounds=[90, 90 - D, D, 0] * u.deg,
        spacing=[-D, -D] * u.deg,
    )[0]
    assert original is block and original["site_ids"] == ("pole-a", "pole-b", "site")
    assert identity == ds.file.sha256
    np.testing.assert_array_equal(terrain.magnitude, [7, 7, 8])
    assert not mask.any()


def test_race_between_verification_and_snapshot(tmp_path, monkeypatch):
    raw = b"geoid\n0,2,4\n10,12,14\n20,22,24\n"
    ds, p = raster(tmp_path, raw)
    verify = Dataset.verify_local

    def swap(dataset, path):
        result = verify(dataset, path)
        p.write_bytes(raw.replace(b"0,2,4", b"1,2,4"))
        return result

    monkeypatch.setattr(Dataset, "verify_local", swap)
    with pytest.raises(ValueError, match="snapshot digest"):
        sample(ds, p, list(grid(179.98, -179.98, 0.005, 0.025)))
