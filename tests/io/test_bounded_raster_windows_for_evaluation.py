from hashlib import sha256

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.data import DatasetFile

from pygeoid.io._catalogue import Dataset
from pygeoid.io._terrain_window import _terrain_window
from pygeoid.io._topography_grid import _verified_topography_grid

D = 1 / 60
NODATA = -9999


def raster(tmp_path, z):
    path = tmp_path / "raster.bin"
    raw = b"geoid\n" + np.asarray(z, dtype="<i2").tobytes()
    path.write_bytes(raw)
    source = DatasetFile(
        "raster", "v1", "raster.bin", len(raw), sha256(raw).hexdigest()
    )
    return Dataset(
        "synthetic",
        source,
        "terrain",
        "description",
        "provider",
        "citation",
        "terms",
        "digest",
        "date",
    ), path


def decoder(shape, events):
    def decode(stream, rows, columns):
        assert rows.step is columns.step is None
        values = []
        ref = stream.readline().decode("ascii").strip()
        first = stream.tell()
        for i in range(rows.start, rows.stop):
            stream.seek(first + 2 * (i * shape[1] + columns.start))
            data = stream.read(2 * (columns.stop - columns.start))
            values.append(np.frombuffer(data, dtype="<i2"))
        z = np.array(values)
        events.append((rows.start, rows.stop, columns.start, columns.stop))
        return z * u.m, z == NODATA, ref

    return decode


def full_decoder(shape):
    def decode(stream):
        ref = stream.readline().decode("ascii").strip()
        z = np.frombuffer(stream.read(), dtype="<i2").reshape(shape)
        return z * u.m, z == NODATA, ref

    return decode


def block(lat, lon, missing=None):
    wrapped = (np.asarray(lon) + 180) % 360 - 180
    return dict(
        latitude=np.array(lat) * u.deg,
        longitude=wrapped * u.deg,
        unwrapped=np.array(lon) * u.deg,
        height=np.full(len(lat), 23) * u.m,
        missing=np.zeros(len(lat), bool) if missing is None else missing,
        ids=np.arange(len(lat)),
        physical_id=np.arange(len(lat)),
    )


def compare(dataset, path, z, blocks, options, *, limit=4):
    events = []
    kw = dict(vertical_reference="geoid", source_limit=1000000)
    bounded = list(
        _terrain_window(
            dataset,
            path,
            decoder(z.shape, events),
            blocks,
            shape=z.shape,
            block_limit=8,
            window_limit=limit,
            **kw,
            **options,
        )
    )
    full = list(
        _verified_topography_grid(
            dataset,
            path,
            full_decoder(z.shape),
            blocks,
            **kw,
            **options,
        )
    )
    for original, a, b in zip(blocks, bounded, full, strict=True):
        assert a[0] == b[0] == dataset.file.sha256
        assert a[1] is b[1] is original
        np.testing.assert_array_equal(a[1]["height"].magnitude, 23)
        np.testing.assert_array_equal(a[3], b[3])
        # Same physical interpolator and original axes, with separate
        # independently checked masks; absolute bound also covers about
        # 1e-11 of fractional index error at the antimeridian.
        np.testing.assert_allclose(a[2].m_as(u.m), b[2].m_as(u.m), rtol=0, atol=2e-9)
    for r0, r1, c0, c1 in events:
        assert 0 <= r0 < r1 <= z.shape[0]
        assert 0 <= c0 < c1 <= z.shape[1]
        assert (r1 - r0) * (c1 - c0) <= limit
    return bounded, events


@pytest.mark.parametrize("descending_lon", [False, True])
def test_crop_crosses_antimeridian_nodata_and_original_orientation(
    tmp_path, descending_lon
):
    # Linear plane in original row and column: -10+10*i+2*j;
    # one missing corner, negative offshore values, explicit zero.
    z = np.arange(4)[:, None] * 10 + np.arange(5) * 2 - 10
    z[-1, -1] = NODATA
    l0 = 180 - D
    l1 = l0 + 4 * D
    if descending_lon:
        z = z[:, ::-1]
        l0, l1 = l1, l0
    ds, path = raster(tmp_path, z)
    # Compute the exact printed binary64 registered node in its original
    # axis direction. A mathematically equal expression rounded to the
    # other side would have a nonzero missing-neighbour weight.
    exact_column = l0 - D if descending_lon else l0 + 3 * D
    b = block(
        [3 * D, 2.5 * D, 2 * D, 0.5 * D, 0, 0, 5 * D, D],
        [
            180 - D,
            180 - D / 2,
            180,
            180 + 2.5 * D,
            180 + 3 * D,
            exact_column,
            180,
            180 + D,
        ],
        [False, False, False, False, False, False, False, True],
    )
    options = dict(
        bounds=[3 * D, 0, l0, l1] * u.deg,
        spacing=[-D, -D if descending_lon else D] * u.deg,
        registration="gridline",
        seam="none",
    )
    result, reads = compare(ds, path, z, [b], options)
    heights, missing = result[0][2:]
    expected = [-10, -4, 2, np.nan, np.nan, 26, np.nan, np.nan]
    np.testing.assert_allclose(heights.m_as(u.m), expected, atol=2e-9, rtol=0)
    np.testing.assert_array_equal(missing, np.isnan(expected))
    # Original first sample is on the opposite storage column when
    # longitudes descend. The decoder always receives increasing
    # original storage slices, never a reversed or wrapped offset.
    assert reads[0][:2] == (0, 2)
    assert reads[0][2:] == ((3, 5) if descending_lon else (0, 2))
    assert b["longitude"].magnitude[3] < -179
    assert b["unwrapped"].magnitude[3] > 180
    assert all((r1 - r0, c1 - c0) == (2, 2) for r0, r1, c0, c1 in reads)


def test_pixel_centres_and_zero_weight_neighbours(tmp_path):
    z = np.array([[0, NODATA, 5], [2, 4, 6], [8, 9, 10]])
    ds, path = raster(tmp_path, z)
    b = block([2.5 * D, 2 * D, 1.5 * D, 3 * D], [0.5 * D, D, D, 0.5 * D])
    options = dict(
        bounds=[3 * D, 0, 0, 3 * D] * u.deg,
        spacing=[-D, D] * u.deg,
        registration="pixel",
        seam="none",
    )
    result, reads = compare(ds, path, z, [b], options)
    np.testing.assert_allclose(
        result[0][2].magnitude, [0, np.nan, 3, np.nan], atol=2e-9, rtol=0
    )
    assert result[0][3].tolist() == [False, True, False, True]
    # Pole/edge outside actual centre support is not extrapolated.
    assert len(reads) <= 3


@pytest.mark.parametrize("descending_lon", [False, True])
def test_periodic_duplicate_seam_only_bounded_reads(tmp_path, descending_lon):
    # Legal one-arcminute full circle, only two latitude rows: small
    # in-memory full reference. Last column is the duplicate first.
    cols = np.arange(21601) % 21600
    z = np.vstack([cols % 10 - 3, cols % 10 + 10])
    z[0, [0, -1]] = NODATA
    l0, l1 = -180, 180
    if descending_lon:
        z = z[:, ::-1]
        l0, l1 = l1, l0
    ds, path = raster(tmp_path, z)
    b = block(
        [0, D, D, D, D, 0], [-180, 180, 180 + D / 4, -180 - D / 4, -180, 180 + D / 4]
    )
    options = dict(
        bounds=[0, D, l0, l1] * u.deg,
        spacing=[D, -D if descending_lon else D] * u.deg,
        registration="gridline",
        seam="duplicate",
    )
    result, events = compare(ds, path, z, [b], options)
    np.testing.assert_allclose(
        result[0][2].magnitude,
        [np.nan, 10, 10.25, 12.25, 10, np.nan],
        atol=2e-9,
        rtol=0,
    )
    assert result[0][3].tolist() == [True, False, False, False, False, True]
    assert any(c0 == 0 for _, _, c0, _ in events)
    assert any(c1 == 21601 for *_, c1 in events)
    assert sum((r1 - r0) * (c1 - c0) for r0, r1, c0, c1 in events) < 50
    # Invalid duplicate on a touched row is rejected, even when the
    # selected samples would otherwise use just the first seam copy.
    bad = z.copy()
    bad[1, -1] += 1
    bad_ds, bad_path = raster(tmp_path, bad)
    with pytest.raises(ValueError, match="seam"):
        list(
            _terrain_window(
                bad_ds,
                bad_path,
                decoder(bad.shape, []),
                [b],
                shape=bad.shape,
                source_limit=1000000,
                block_limit=8,
                window_limit=4,
                vertical_reference="geoid",
                **options,
            )
        )


def test_verified_relocation_no_decode_on_missing_and_invalid_window(tmp_path):
    z = np.arange(16).reshape(4, 4)
    ds, path = raster(tmp_path, z)
    moved = tmp_path / "renamed"
    path.rename(moved)
    options = dict(
        bounds=[3 * D, 0, 0, 3 * D] * u.deg,
        spacing=[-D, D] * u.deg,
        registration="gridline",
        seam="none",
    )
    b = block([2.5 * D, D], [0.5 * D, D], [False, True])
    result, events = compare(ds, moved, z, [b], options)
    assert result[0][0] == ds.file.sha256 and len(events) == 1
    miss = block([5 * D, D], [D, D], [False, True])
    _, events = compare(ds, moved, z, [miss], options)
    assert not events
    args = dict(
        shape=z.shape,
        source_limit=10000,
        block_limit=8,
        window_limit=4,
        vertical_reference="geoid",
        **options,
    )
    for update in (
        dict(block_limit=1),
        dict(window_limit=3),
        dict(vertical_reference="ellipsoid"),
    ):
        with pytest.raises(ValueError):
            list(
                _terrain_window(ds, moved, decoder(z.shape, []), [b], **(args | update))
            )
    for bad in (
        lambda *args: (np.zeros((1, 1)) * u.m, [[False]], "geoid"),
        lambda *args: (np.zeros((2, 2)) * u.m, np.zeros((2, 2), int), "geoid"),
        lambda *args: (np.zeros((2, 2)) * u.m, np.zeros((2, 2), bool), "other"),
    ):
        with pytest.raises(ValueError):
            list(_terrain_window(ds, moved, bad, [b], **args))
    raw = moved.read_bytes()
    moved.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    calls = []
    with pytest.raises(ValueError):
        list(_terrain_window(ds, moved, decoder(z.shape, calls), [b], **args))
    assert not calls


def test_polar_row_checked_in_chunks(tmp_path):
    z = np.array([[7] * 9, list(range(9))])
    ds, path = raster(tmp_path, z)
    options = dict(
        bounds=[90, 90 - D, 0, 8 * D] * u.deg,
        spacing=[-D, D] * u.deg,
        registration="gridline",
        seam="none",
    )
    b = block([90, 90 - D], [0, 0])
    result, events = compare(ds, path, z, [b], options)
    np.testing.assert_array_equal(result[0][2].magnitude, [7, 0])
    assert any(c1 == 9 for _, _, _, c1 in events)
    z[0, -1] = 8
    ds, path = raster(tmp_path, z)
    with pytest.raises(ValueError, match="pole"):
        list(
            _terrain_window(
                ds,
                path,
                decoder(z.shape, []),
                [b],
                shape=z.shape,
                source_limit=10000,
                block_limit=8,
                window_limit=4,
                vertical_reference="geoid",
                **options,
            )
        )


def test_lazy_blocks_do_not_decode_distant_stencil(tmp_path):
    z = np.arange(10000, dtype=np.int16).reshape(100, 100)
    ds, path = raster(tmp_path, z)
    first = block([0.5 * D], [0.5 * D])
    second = block([98.5 * D], [98.5 * D])
    seen, events = [], []

    def blocks():
        for b in (first, second):
            seen.append(b)
            yield b

    iterator = _terrain_window(
        ds,
        path,
        decoder(z.shape, events),
        blocks(),
        bounds=[0, 99 * D, 0, 99 * D] * u.deg,
        shape=z.shape,
        spacing=[D, D] * u.deg,
        registration="gridline",
        vertical_reference="geoid",
        seam="none",
        source_limit=100000,
        block_limit=1,
        window_limit=4,
    )
    assert not seen and not events
    source, returned, height, missing = next(iterator)
    assert returned is first and source == ds.file.sha256
    assert height.m_as(u.m).tolist() == [50.5] and missing.tolist() == [False]
    iterator.close()
    assert seen == [first] and events == [(0, 2, 0, 2)]
