"""Synthetic one-arcminute ice-surface registration and datum controls."""

from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.data import DatasetFile
from thegeodesy.geometry import Ellipsoid
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch
from thegeodesy.referencing.heights import VerticalReference

from pygeoid.io._catalogue import Dataset
from pygeoid.io._topography_grid import (
    _topography_surface,
    _verified_topography_surface,
)
from pygeoid.models import GlobalGravityModel

D = 1 / 60
REF = VerticalReference("orthometric", "synthetic geoid", None)


def surface(reverse=False, pixel=False, masked=False):
    # Physical plane H=10+4*row+6*column, node units of arcminute.
    h = np.array([[10, 16, 22], [14, 20, 26], [18, 24, 30.0]])
    m = np.zeros((3, 3), bool)
    if masked:
        m[1, 1] = True
    bounds = [0, (3 if pixel else 2) * D, 180, 180 + (3 if pixel else 2) * D]
    spacing = [D, D]
    if reverse:
        bounds = [bounds[1], bounds[0], bounds[3], bounds[2]]
        spacing = [-D, -D]
        h, m = h[::-1, ::-1], m[::-1, ::-1]
    return _topography_surface(
        bounds * u.deg,
        spacing * u.deg,
        h * u.m,
        registration="pixel" if pixel else "gridline",
        reference=REF,
        seam="none",
        missing=m,
        source_identity="synthetic ice",
        surface_kind="ice-surface",
    )


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("pixel", [False, True])
def test_cropped_surface_and_original_cell_ownership(reverse, pixel):
    tile = surface(reverse, pixel)
    offset = 0.5 if pixel else 0.0
    py = np.array([0.25, 1.25, 2, 0, -1]) + offset
    px = np.array([0.5, 1.5, 2, 0, 0]) + offset
    block = dict(
        latitude=py * D * u.deg,
        unwrapped=(180 + px * D) * u.deg,
        missing=[False, False, False, True, False],
        ids=[1, 2, 3, 4, 5],
        physical_id=[1, 2, 3, 4, 5],
        height=[77] * 5 * u.m,
    )
    original, result = tile.sample_block(block)
    assert original is block and result.reference == REF
    assert result.source_identity == "synthetic ice"
    assert result.surface_kind == "ice-surface"
    assert tile.registration == ("pixel" if pixel else "gridline")
    np.testing.assert_allclose(
        result.heights.magnitude[:3], [14, 24, 30], atol=2e-10, rtol=0
    )
    np.testing.assert_array_equal(result.missing, [False, False, False, True, True])
    assert np.isnan(result.heights.magnitude[3:]).all()
    expected = [[1, 1], [0, 0], [0, 0]] if reverse else [[0, 0], [1, 1], [1, 1]]
    np.testing.assert_array_equal(result.cells, expected + [[-1, -1], [-1, -1]])
    np.testing.assert_array_equal(block["height"].magnitude, [77] * 5)
    assert not tile.heights.magnitude.flags.writeable


def test_missing_and_exact_node():
    tile = surface(masked=True)
    out = tile.sample(
        [0, 0.5 * D, D] * u.deg,
        [180, 180 + 0.5 * D, 180 + D] * u.deg,
        missing=[False] * 3,
    )
    assert out.heights.magnitude[0] == 10
    np.testing.assert_array_equal(out.missing, [False, True, True])
    np.testing.assert_array_equal(out.cells, [[0, 0], [0, 0], [1, 1]])


def test_duplicate_seam_retains_storage_ownership():
    # One latitude band, one-minute global longitude (small 2-row synthetic).
    x = np.arange(21601) * D
    z = np.tile(np.cos(np.deg2rad(x)), (2, 1))
    z[:, -1] = z[:, 0]
    tile = _topography_surface(
        [0, D, 0, 360] * u.deg,
        [D, D] * u.deg,
        z * u.m,
        registration="gridline",
        reference=REF,
        seam="duplicate",
        missing=np.zeros(z.shape, bool),
        source_identity="synthetic seam",
        surface_kind="ice-surface",
    )
    out = tile.sample(
        [D / 2] * 4 * u.deg, [-D / 2, 360 - D / 2, 360, 0] * u.deg, missing=[False] * 4
    )
    np.testing.assert_allclose(
        out.heights.magnitude, [0.5 * (z[0, -2] + 1)] * 2 + [1, 1], atol=2e-12, rtol=0
    )
    np.testing.assert_array_equal(out.cells, [[0, 21599], [0, 21599], [0, 0], [0, 0]])
    reverse = _topography_surface(
        [D, 0, 360, 0] * u.deg,
        [-D, -D] * u.deg,
        z[::-1, ::-1] * u.m,
        registration="gridline",
        reference=REF,
        seam="duplicate",
        missing=np.zeros(z.shape, bool),
        source_identity="reverse seam",
        surface_kind="ice-surface",
    )
    result = reverse.sample(
        [D / 2] * 4 * u.deg, [-D / 2, 360 - D / 2, 360, 0] * u.deg, missing=[False] * 4
    )
    np.testing.assert_array_equal(result.heights.magnitude, out.heights.magnitude)
    np.testing.assert_array_equal(
        result.cells, [[0, 0], [0, 0], [0, 21599], [0, 21599]]
    )

    with pytest.raises(ValueError, match="seam"):
        _topography_surface(
            [0, D, 0, 360] * u.deg,
            [D, D] * u.deg,
            (z + np.eye(*z.shape)) * u.m,
            registration="gridline",
            reference=REF,
            seam="duplicate",
            missing=np.zeros(z.shape, bool),
            source_identity="bad",
            surface_kind="ice-surface",
        )


def test_verified_tile_exact_datum_and_budget(tmp_path):
    raw = b"10,16\n14,20\n"
    p = tmp_path / "ice.csv"
    p.write_bytes(raw)
    dataset = Dataset(
        "synthetic",
        DatasetFile("ice", "v1", "ice.csv", len(raw), sha256(raw).hexdigest()),
        "terrain",
        "description",
        "provider",
        "citation",
        "terms",
        "digest",
        "date",
    )
    calls = []

    def decode(stream):
        calls.append(1)
        return (
            np.loadtxt(stream, delimiter=",") * u.m,
            np.zeros((2, 2), bool),
            REF,
            "ice-surface",
        )

    kw = dict(
        bounds=[0, D, 180, 180 + D] * u.deg,
        spacing=[D, D] * u.deg,
        shape=(2, 2),
        registration="gridline",
        reference=REF,
        seam="none",
        surface_kind="ice-surface",
        source_limit=100,
        cell_limit=4,
    )
    tile = _verified_topography_surface(dataset, p, decode, **kw)
    assert tile.source_identity == dataset.file.sha256
    s = tile.sample([D / 2] * u.deg, [180 + D / 2] * u.deg, missing=[False])
    assert s.heights.magnitude[0] == pytest.approx(15, abs=2e-10, rel=0)
    with pytest.raises(ValueError, match="bounded"):
        _verified_topography_surface(dataset, p, decode, **(kw | {"cell_limit": 3}))
    assert len(calls) == 1
    with pytest.raises(ValueError, match="reference"):
        _verified_topography_surface(
            dataset,
            p,
            decode,
            **(kw | {"reference": VerticalReference("orthometric", "other", None)}),
        )

    def bedrock(stream):
        h, m, ref, _ = decode(stream)
        return h, m, ref, "bedrock"

    with pytest.raises(ValueError, match="surface kind"):
        _verified_topography_surface(dataset, p, bedrock, **kw)
    p.write_bytes(raw.replace(b"10", b"11"))
    with pytest.raises(ValueError):
        _verified_topography_surface(dataset, p, decode, **kw)


def test_surface_independent_of_evaluated_gravity():
    tile = surface()
    m = GlobalGravityModel(
        name="synthetic",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics([1], [0]),
    )
    kw = dict(
        ellipsoid=Ellipsoid("sphere", "Earth", 2 * u.m, 0),
        frame="F",
        epoch=Epoch(2451545, scale="tt"),
        tide_system="zero-tide",
        mask=[[False, False]],
    )
    samples = []
    potentials = []
    for chosen in (m, replace(m, gm=17 * u.m**3 / u.s**2)):
        g = chosen.evaluate_grid(
            [D / 2] * u.deg, [180, 180 + D / 2] * u.deg, 77 * u.m, **kw
        )
        y, x = np.meshgrid(
            g.latitude.m_as(u.deg), g.longitude.m_as(u.deg), indexing="ij"
        )
        samples.append(tile.sample(y * u.deg, x * u.deg, missing=g.mask))
        potentials.append(g.gravitational_potential.nominal.magnitude)
        np.testing.assert_array_equal(g.height.magnitude, 77)
    assert np.all(potentials[1] > potentials[0])
    np.testing.assert_array_equal(
        samples[0].heights.magnitude, samples[1].heights.magnitude
    )
    np.testing.assert_allclose(
        samples[0].heights.magnitude, [[12, 15]], rtol=0, atol=2e-10
    )


def test_direct_surface_rejects_invalid_type_and_pixel_edges():
    tile = surface(pixel=True)
    with pytest.raises(ValueError, match="ice surface"):
        replace(tile, surface_kind="bedrock")
    with pytest.raises(ValueError, match="ice surface"):
        replace(tile, reference=VerticalReference("ellipsoidal", "other", None))
    with pytest.raises(ValueError, match="Pixel edges"):
        replace(tile, latitude=[90 - 2 * D, 90 - D, 90] * u.deg)
