from hashlib import sha256

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.data import DatasetFile
from thegeodesy.fields import FieldSites
from thegeodesy.geometry import Ellipsoid, paired_sites
from thegeodesy.gravity import LevelEllipsoid
from thegeodesy.referencing import Epoch

from pygeoid.io import Dataset, GlobalModelSelection
from pygeoid.models import GlobalGravityModel, GravityReference

GM_UNIT = u.m**3 / u.s**2
POTENTIAL_UNIT = u.m**2 / u.s**2
ACCEL_UNIT = u.m / u.s**2


def test_pinned_field_reference_change_and_labelled_sites(tmp_path):
    # A tiny fully normalised, phase-free static field. Degree zero
    # represents a physical GM of 4 m³/s², regardless of expansion constants.
    raw = b"""modelname Synthetic
product_type gravity_field
earth_gravity_constant 4
radius 2
max_degree 2
errors no
norm fully_normalized
tide_system zero_tide
end_of_head
gfc 0 0 1 0
gfc 1 0 0.125 0
gfc 1 1 0 0
gfc 2 0 -0.0625 0
gfc 2 1 0 0
gfc 2 2 0 0.03125
"""
    path = tmp_path / "synthetic.gfc"
    path.write_bytes(raw)
    digest = sha256(raw).hexdigest()
    page = "https://example.invalid/list"
    entry = Dataset(
        "synthetic",
        DatasetFile(
            "synthetic",
            "v1",
            path.name,
            len(raw),
            digest,
            "https://example.invalid/synthetic.gfc",
        ),
        "gravity",
        "Synthetic reference control",
        "synthetic",
        "synthetic",
        "synthetic",
        "digest",
        "2026-01-01",
    )
    pinned = GlobalModelSelection.from_listing(
        '<a href="synthetic.gfc">Synthetic</a>',
        requested=page,
        final=page,
        history=[page],
        approved_origins=(),
        entries=[("Synthetic", "gfc", None, entry)],
        model="Synthetic",
        edition="v1",
        representation="gfc",
        catalogue_id="synthetic",
        sha256=digest,
    )
    options = dict(
        name="Synthetic",
        body="Earth",
        degree=2,
        tide_system="zero-tide",
        digest=digest,
        frame="F",
    )
    model = pinned.open(path, **options)
    direct = GlobalGravityModel.from_file(path, frame="F")
    assert model.source.sha256 == digest
    np.testing.assert_array_equal(model.coefficients.cosine, direct.coefficients.cosine)
    np.testing.assert_array_equal(model.coefficients.sine, direct.coefficients.sine)
    assert model.source is not None
    assert "Catalogue synthetic, edition v1" in model.source.notes

    epoch = Epoch(2451545, scale="tt")
    surface = Ellipsoid("Synthetic sphere", "Earth", 3 * u.m, 0)
    normal = LevelEllipsoid(surface, 6 * GM_UNIT, 0 * u.rad / u.s)
    reference = GravityReference(
        normal,
        radius=1 * u.m,
        u0=2 * POTENTIAL_UNIT,
        epoch=epoch,
        tide_system="zero-tide",
        datum="synthetic datum",
        provenance="synthetic normal field",
    )
    assert reference.gm == 6 * GM_UNIT
    assert reference.u0 == normal.surface_potential
    assert reference.ellipsoid.semi_major_axis == 3 * u.m
    assert model.gm == 4 * GM_UNIT
    assert model.radius == 2 * u.m

    changed = model.with_reference(gm=2 * GM_UNIT, radius=reference.radius)
    assert changed.source is model.source
    assert changed.gm == 2 * GM_UNIT and changed.radius == 1 * u.m
    assert changed.gm * changed.coefficients.cosine[0] == model.gm
    assert changed.gm != reference.gm
    assert changed.radius != reference.ellipsoid.semi_major_axis
    assert (changed.frame, changed.tide_system, changed.degree) == ("F", "zero-tide", 2)
    # Exact powers of two, not an approximate empirical correction.
    factor = np.array([2, 4, 4, 8, 8, 8])
    np.testing.assert_array_equal(
        changed.coefficients.cosine, model.coefficients.cosine * factor
    )
    np.testing.assert_array_equal(
        changed.coefficients.sine, model.coefficients.sine * factor
    )

    lat = np.array([0, 30, 90])
    lon = np.array([45, -45, 120])
    h = np.array([0, 1, 2])
    points = paired_sites(
        ["station", "station", "pole"],
        lat * u.deg,
        lon * u.deg,
        h * u.m,
        ellipsoid=reference.ellipsoid,
        frame="F",
        epoch=reference.epoch,
    )
    sites = FieldSites(dict(zip(("b", "a", "p"), points, strict=True)))
    kw = dict(
        tide_system=reference.tide_system,
        mask=[False, False, False],
        pole_longitudes={"p": 120 * u.deg},
        omega=reference.omega,
    )

    # Independent degree-by-degree potential and downward radial derivative
    # on this spherical surface at r=a+h. No normal GM enters the truth.
    r = 3 + h
    phi, lam = np.deg2rad(lat), np.deg2rad(lon)
    terms = np.array(
        [
            np.ones(3),
            (2 / r) * np.sqrt(3) * np.sin(phi) / 8,
            (2 / r) ** 2
            * (
                -np.sqrt(5) * (3 * np.sin(phi) ** 2 - 1) / 32
                + np.sqrt(15) * np.cos(phi) ** 2 * np.sin(2 * lam) / 64
            ),
        ]
    )
    for degree in (0, 1, 2):
        expect_v = 4 / r * terms[: degree + 1].sum(axis=0)
        expect_down = (
            4
            / r**2
            * (np.arange(1, degree + 2)[:, None] * terms[: degree + 1]).sum(axis=0)
        )
        for m in (model, changed):
            result = m.select(max_degree=degree).evaluate_sites(sites, **kw)
            assert result.sites is sites and result.ids == ("b", "a", "p")
            assert result.mask == (False, False, False)
            assert result.model.degree == degree
            np.testing.assert_allclose(
                result.gravitational_potential.values.nominal.m_as(POTENTIAL_UNIT),
                expect_v,
                atol=3e-14,
                rtol=0,
            )
            assert result.gravitational_acceleration.frame == "NED"
            np.testing.assert_allclose(
                result.gravitational_acceleration.components[2].values.nominal.m_as(
                    ACCEL_UNIT
                ),
                expect_down,
                atol=3e-14,
                rtol=0,
            )

    # Reject mismatched pinned identity, a zero expansion radius and an
    # unrequested permanent-tide conversion.
    with pytest.raises(ValueError):
        pinned.open(path, **(options | {"degree": 1}))
    with pytest.raises(ValueError):
        model.with_reference(gm=model.gm, radius=0 * u.m)
    with pytest.raises(ValueError):
        changed.evaluate_sites(sites, **(kw | {"tide_system": "mean-tide"}))
