"""Offline archive-to-site regression with an independent Cartesian field."""

from hashlib import sha256
from zipfile import ZipFile

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.data import DatasetFile
from thegeodesy.fields import FieldSites
from thegeodesy.geometry import Ellipsoid, paired_sites
from thegeodesy.referencing import Epoch

from pygeoid.io import GlobalModelSelection
from pygeoid.io._catalogue import Dataset

_RAW = (
    b"modelname Tesseral\nproduct_type gravity_field\n"
    b"earth_gravity_constant 4\nradius 2\nmax_degree 2\n"
    b"norm fully_normalized\nerrors no\ntide_system zero_tide\nend_of_head\n"
    b"gfc 0 0 1 0\ngfc 1 0 0 0\ngfc 1 1 0 0\n"
    b"gfc 2 0 0 0\ngfc 2 1 0.03 -0.02\ngfc 2 2 0.01 0.04\n"
)


def test_verified_archive_to_sites(tmp_path):
    path = tmp_path / "models.zip"
    member = "selected.gfc"
    with ZipFile(path, "w") as archive:
        archive.writestr("other.gfc", _RAW.replace(b"0.03", b"0.09"))
        archive.writestr(member, _RAW)
    digest = sha256(path.read_bytes()).hexdigest()
    page = "https://example.invalid/list"
    url = f"https://example.invalid/{path.name}"
    dataset = Dataset(
        "synthetic",
        DatasetFile("test", "v1", path.name, path.stat().st_size, digest, url),
        "gravity",
        "description",
        "provider",
        "citation",
        "terms",
        "digest",
        "2026-12-31",
    )
    listing = f'<a href="{url}">Tesseral</a>'
    selected = GlobalModelSelection.from_listing(
        listing,
        requested=page,
        final=page,
        history=[page],
        approved_origins=(),
        entries=[("Tesseral", "zip", member, dataset)],
        model="Tesseral",
        edition="v1",
        representation="zip",
        member=member,
        catalogue_id="test",
        sha256=digest,
    )
    expected = dict(
        name="Tesseral",
        body="Earth",
        degree=2,
        frame="F",
        tide_system="zero-tide",
        digest=sha256(_RAW).hexdigest(),
    )
    assert selected.listing_sha256 == sha256(listing.encode()).hexdigest()
    with pytest.raises(ValueError):
        selected.open(path, **(expected | {"tide_system": "tide-free"}))
    with pytest.raises(ValueError, match="member digest"):
        selected.open(path, **(expected | {"digest": digest}))
    model = selected.open(dataset.verify_local(path), **expected)
    assert model.source.sha256 == digest
    assert model.source.member == member
    assert f"Selected content SHA-256 {expected['digest']}" in model.source.notes
    assert f"Listing SHA-256 {selected.listing_sha256}" in model.source.notes
    assert "Catalogue test, edition v1" in model.source.notes
    assert model.degree == 2 and model.frame == "F"
    lat, lon, height = np.array(
        [[35, 70, 1], [-20, -110, 0], [35, 70, 1], [15, -65, 2]]
    ).T
    epoch = Epoch(2451545, scale="tt")
    points = paired_sites(
        ["a", "b", "a", "d"],
        lat * u.deg,
        lon * u.deg,
        height * u.m,
        ellipsoid=Ellipsoid("Sphere", "Earth", 2 * u.m, 0),
        frame="F",
        epoch=epoch,
    )
    ids = ("first", "second", "duplicate", "masked")
    sites = FieldSites(dict(zip(ids, points, strict=True)))
    mask = (False, False, False, True)
    result = model.evaluate_sites(
        sites, tide_system="zero-tide", mask=mask, pole_longitudes={}, block_size=2
    )
    assert result.ids == ids
    assert result.mask == mask and result.sites is sites and result.model is model
    assert result.gravitational_potential.active.ids == ids[:-1]
    # Fully normalised, phase-free degree 2: V=GM/r+GM R² Q/r⁵.
    # Q=sqrt(15) [C21*x*z + S21*y*z + C22*(x²-y²)/2 + S22*x*y].
    # Differentiate this Cartesian quadratic before projecting to NED.
    v, g = [], []
    for phi, lam, r in zip(np.deg2rad(lat), np.deg2rad(lon), 2 + height, strict=True):
        up = np.array(
            [np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi)]
        )
        north = np.array(
            [-np.sin(phi) * np.cos(lam), -np.sin(phi) * np.sin(lam), np.cos(phi)]
        )
        east = np.array([-np.sin(lam), np.cos(lam), 0])
        pos = r * up
        x, y, z = pos
        q = np.sqrt(15) * (
            0.03 * x * z - 0.02 * y * z + 0.005 * (x * x - y * y) + 0.04 * x * y
        )
        dq = np.sqrt(15) * np.array(
            [
                0.03 * z + 0.01 * x + 0.04 * y,
                -0.02 * z - 0.01 * y + 0.04 * x,
                0.03 * x - 0.02 * y,
            ]
        )
        v.append(4 / r + 16 * q / r**5)
        xyz = -4 * pos / r**3 + 16 * (dq / r**5 - 5 * q * pos / r**7)
        g.append(np.stack((north, east, -up)) @ xyz)
    potential = result.gravitational_potential.values.nominal.m_as(u.m**2 / u.s**2)
    components = result.gravitational_acceleration.components
    assert all(c.ids == ids and c.mask == mask for c in components)
    gravity = np.column_stack([c.values.nominal.m_as(u.m / u.s**2) for c in components])
    # At unit-order field magnitudes, 3e-14 is a conservative binary64
    # round-off allowance for trigonometry, projections and short sums.
    np.testing.assert_allclose(potential, v, atol=3e-14, rtol=0)
    np.testing.assert_allclose(gravity, g, atol=3e-14, rtol=0)
    assert potential[0] == potential[2]
    np.testing.assert_array_equal(gravity[0], gravity[2])
