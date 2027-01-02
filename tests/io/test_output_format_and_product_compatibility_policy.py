from dataclasses import replace
from pathlib import Path

import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.io._constituent_output import _encode_ocean_tides
from pygeoid.io._output_profile import _output_profile, _OutputProduct
from pygeoid.io._static_gfc import _encode_static_gfc
from pygeoid.io._temporal_output import _encode_temporal_gfc
from pygeoid.models import GlobalGravityModel, ModelSource, TemporalGravityModel

PRODUCTS = [
    (_OutputProduct.STATIC_GRAVITY, _encode_static_gfc),
    (_OutputProduct.TEMPORAL_GRAVITY, _encode_temporal_gfc),
    (_OutputProduct.OCEAN_TIDES, _encode_ocean_tides),
]


@pytest.mark.parametrize("product,writer", PRODUCTS)
@pytest.mark.parametrize(
    "path,options,container,member",
    [
        ("small.GFC", {}, "text", None),
        (Path("small.v1.gfc"), {}, "text", None),
        ("unknown", {"format": "ICGEM"}, "text", None),
        ("misleading.csv", {"format": "icgem"}, "text", None),
        ("small.gfc.ZIP", {"member": "Nested/File.GFC"}, "zip", "Nested/File.GFC"),
        (
            "small.ZIP",
            {"member": "nested/file.bin", "format": "IcGeM"},
            "zip",
            "nested/file.bin",
        ),
    ],
)
def test_writer_families_are_independent_of_destination(
    product, writer, path, options, container, member
):
    profile = _output_profile(product, path, **options)
    assert profile.product is product
    assert profile.format == "icgem"
    assert profile.container == container
    assert profile.member == member
    assert profile.writer is writer
    with pytest.raises(AttributeError):
        profile.member = "other"


@pytest.mark.parametrize("product,writer", PRODUCTS)
@pytest.mark.parametrize(
    "path,options",
    [
        ("unknown", {}),
        ("misleading.gfc.csv", {}),
        ("a.gfc", {"format": "json"}),
        ("a.gfc", {"format": False}),
        ("a.gfc", {"format": "icgem2.0"}),
        ("a.gfc", {"format": " icgem"}),
        ("a.gfc", {"member": "member.gfc"}),
        ("a.zip", {}),
        ("a.zip", {"member": "file.csv"}),
        ("a.zip", {"member": "../file.gfc"}),
        ("a.zip", {"member": "nested/"}),
        ("a.zip", {"member": "C:/file.gfc"}),
        ("a.zip", {"member": "NUL.gfc"}),
        ("a.zip", {"member": "nested\\file.gfc"}),
        ("a.tar.GZ", {"format": "icgem"}),
        ("a.zip", {"member": "nested.zip", "format": "icgem"}),
    ],
)
def test_incompatible_destination(product, writer, path, options):
    with pytest.raises(ValueError):
        _output_profile(product, path, **options)


def test_typed_scientific_models():
    common = dict(
        name="Synthetic",
        body="Earth",
        frame=None,
        gm=4e14 * u.m**3 / u.s**2,
        radius=6e6 * u.m,
        tide_system=None,
    )
    static = GlobalGravityModel(**common, coefficients=Harmonics([1], [0]))
    temporal = TemporalGravityModel(
        **common,
        degree=0,
        entries=[((2000, 2001, ("base", (1, 0)), ()),)],
        convention="model-years",
        source=ModelSource("Synthetic", "0" * 64),
    )
    assert _output_profile(static, "a.gfc").writer is _encode_static_gfc
    assert _output_profile(temporal, "a.gfc").writer is _encode_temporal_gfc
    for model in (static, temporal):
        with pytest.raises(ValueError, match="central body"):
            _output_profile(replace(model, body="Moon"), "a.gfc")


@pytest.mark.parametrize(
    "product", [None, object(), "gravity_field", "ocean_tides", {}, GlobalGravityModel]
)
def test_unsupported_untyped_products(product):
    with pytest.raises(ValueError, match="scientific output product"):
        _output_profile(product, "a.gfc", format="icgem")


def test_dispatch_never_reads_calls_writers_or_writes(tmp_path, monkeypatch):
    existing = tmp_path / "existing.gfc"
    existing.write_bytes(b"not model data")
    absent = tmp_path / "missing.zip"

    def forbid(*args, **kwargs):
        raise AssertionError("Pure dispatch must not perform I/O or encode")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", forbid)
        patch.setattr(Path, "stat", forbid)
        patch.setattr("pygeoid.io._output_profile._encode_static_gfc", forbid)
        patch.setattr("pygeoid.io._output_profile._encode_temporal_gfc", forbid)
        patch.setattr("pygeoid.io._output_profile._encode_ocean_tides", forbid)
        for product, _ in PRODUCTS:
            assert _output_profile(product, existing).writer is forbid
            assert _output_profile(product, absent, member="a.gfc").writer is forbid
    assert existing.read_bytes() == b"not model data"
    assert not absent.exists()
