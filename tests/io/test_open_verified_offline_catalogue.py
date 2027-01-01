from dataclasses import replace
from hashlib import sha256
from zipfile import ZipFile

import pytest
from thegeodesy.data import DatasetFile

from pygeoid.io import GlobalModelSelection
from pygeoid.io._catalogue import Dataset, VerifiedDataset
from pygeoid.models import GlobalGravityModel

RAW = (
    b"modelname X\nproduct_type gravity_field\nearth_gravity_constant 4e14\n"
    b"radius 6e6\nmax_degree 0\nerrors no\nend_of_head\ngfc 0 0 1 0\n"
)
OTHER = RAW.replace(b"0 0 1 0", b"0 0 2 0")
EXPECT = dict(
    name="X", body="Earth", degree=0, tide_system=None, digest=sha256(RAW).hexdigest()
)


def select(path, member=None):
    digest = sha256(path.read_bytes()).hexdigest()
    f = DatasetFile(
        "m",
        "v1",
        path.name,
        path.stat().st_size,
        digest,
        f"https://one.invalid/{path.name}",
    )
    dataset = Dataset(
        "synthetic",
        f,
        "gravity",
        "description",
        "provider",
        "citation",
        "terms",
        "digest",
        "2026-12-31",
    )
    page = "https://one.invalid/list"
    kind = "zip" if member else "gfc"
    return GlobalModelSelection.from_listing(
        f'<a href="{path.name}">X</a>',
        requested=page,
        final=page,
        history=[page],
        approved_origins=(),
        entries=[("X", kind, member, dataset)],
        model="X",
        edition="v1",
        representation=kind,
        member=member,
        catalogue_id="m",
        sha256=digest,
    )


def test_local_and_cache(tmp_path):
    p = tmp_path / "model.gfc"
    p.write_bytes(RAW)
    selection = select(p)
    alias = tmp_path / "renamed"
    alias.write_bytes(RAW)
    for item in (alias, VerifiedDataset(selection.dataset, p)):
        result = selection.open(item, **EXPECT)
        assert isinstance(result, GlobalGravityModel)
        assert result.coefficients.cosine.tolist() == [1.0]
        assert result.source.sha256 == EXPECT["digest"]
        assert "Catalogue m, edition v1" in result.source.notes
        assert "Terms: terms" in result.source.notes
    for update in (
        dict(name="Y"),
        dict(body="Moon"),
        dict(degree=1),
        dict(tide_system="zero_tide"),
        dict(digest="0" * 64),
    ):
        with pytest.raises(ValueError):
            selection.open(p, **(EXPECT | update))
    stale = replace(selection.dataset, terms="different terms")
    with pytest.raises(ValueError, match="Stale"):
        selection.open(VerifiedDataset(stale, p), **EXPECT)
    p.write_bytes(OTHER)
    with pytest.raises(ValueError):
        selection.open(VerifiedDataset(selection.dataset, p), **EXPECT)


def test_member_and_digest(tmp_path):
    p = tmp_path / "model.zip"
    with ZipFile(p, "w") as z:
        z.writestr("one.gfc", RAW)
        z.writestr("two.gfc", OTHER)
    selection = select(p, "one.gfc")
    result = selection.open(p, **EXPECT)
    assert result.source.member == "one.gfc"
    assert result.source.sha256 == sha256(p.read_bytes()).hexdigest()
    assert f"Selected content SHA-256 {EXPECT['digest']}" in result.source.notes
    swapped = select(p, "two.gfc")
    with pytest.raises(ValueError, match="member digest"):
        swapped.open(p, **EXPECT)


def test_change_after_initial_verification(tmp_path, monkeypatch):
    p = tmp_path / "model.gfc"
    p.write_bytes(RAW)
    selection = select(p)
    verify = Dataset.verify_local

    def swap(dataset, path):
        verified = verify(dataset, path)
        p.write_bytes(OTHER)
        return verified

    monkeypatch.setattr(Dataset, "verify_local", swap)
    assert len(OTHER) == len(RAW)
    with pytest.raises(ValueError, match="snapshot digest"):
        selection.open(p, **EXPECT)


def test_scaled_selection_is_consistent_with_class_loader(tmp_path):
    from inspect import signature

    from thegeodesy.numerics import Harmonics

    raw = RAW.replace(b"errors no", b"norm unnormalized\nerrors no")
    p = tmp_path / "field.gfc"
    p.write_bytes(raw)
    selected = select(p)
    options = EXPECT | {"digest": sha256(raw).hexdigest()}
    if (
        not hasattr(Harmonics, "from_packed")
        or "exponents" not in signature(Harmonics.from_packed).parameters
    ):
        with pytest.raises(NotImplementedError):
            selected.open(p, **options)
        return
    opened = selected.open(p, **options)
    assert opened.coefficients.cosine.tolist() == [1.0]
    notes = GlobalGravityModel.from_file(p).source.notes
    assert opened.source.notes[: len(notes)] == notes
    with pytest.raises(ValueError, match="unknown_metadata"):
        opened.to_file(tmp_path / "missing-attribution.gfc")
