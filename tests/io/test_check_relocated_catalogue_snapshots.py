from dataclasses import replace
from hashlib import sha256
from zipfile import ZipFile

import pytest
from thegeodesy.data import DatasetFile

from pygeoid.io import GlobalModelSelection, read_icgem
from pygeoid.io._catalogue import Dataset
from pygeoid.io._local_reopen import _reopen_selection


@pytest.mark.parametrize("member", [None, "nested/model.gfc"])
def test_relocated_selection(tmp_path, member):
    raw = (
        b"modelname X\nproduct_type gravity_field\nearth_gravity_constant 4e14\n"
        b"radius 6e6\nmax_degree 1\nerrors no\nend_of_head\ngfc 0 0 1 0\n"
    )
    filename = "model.zip" if member else "model.gfc"
    path = tmp_path / filename
    if member:
        with ZipFile(path, "w") as archive:
            archive.writestr(member, raw)
            archive.writestr("other.gfc", raw)
    else:
        path.write_bytes(raw)
    original = path.read_bytes()
    digest = sha256(original).hexdigest()
    url = f"https://example.invalid/{filename}"
    dataset = Dataset(
        "synthetic",
        DatasetFile("m", "v1", filename, len(original), digest, url),
        "gravity",
        "description",
        "P",
        "citation",
        "terms",
        "digest",
        "2026-12-31",
    )
    page = "https://example.invalid/list"
    kind = "zip" if member else "gfc"
    selection = GlobalModelSelection.from_listing(
        f'<a href="{url}">Alias</a>',
        requested=page,
        final=page,
        history=[page],
        approved_origins=(),
        entries=[("Alias", kind, member, dataset)],
        model="Alias",
        edition="v1",
        representation=kind,
        catalogue_id="m",
        sha256=digest,
        member=member,
    )
    source = read_icgem(path, member=member, zero_degrees=(1,)).source
    path.rename(tmp_path / "relocated")
    relocated = tmp_path / "relocated"
    kw = dict(
        url=url,
        edition="v1",
        terms="terms",
        frame="F",
        zero_degrees=(1,),
        name="X",
        body="Earth",
        degree=1,
        tide_system=None,
    )
    result = _reopen_selection(selection, source, relocated, **kw)
    assert result.source is source
    assert result.frame == "F"
    assert result.coefficients.cosine.tolist() == [1.0, 0.0, 0.0]
    assert result.coefficients.sine.tolist() == [0.0, 0.0, 0.0]
    assert source.sha256 == digest
    if member:
        assert f"Selected content SHA-256 {sha256(raw).hexdigest()}" in source.notes
    for change in (
        dict(url=url + "?v=2"),
        dict(edition="v2"),
        dict(terms="other terms"),
        dict(name="Alias"),
        dict(body="Moon"),
        dict(degree=0),
        dict(degree=True),
        dict(tide_system="zero-tide"),
        dict(zero_degrees=()),
    ):
        with pytest.raises(ValueError):
            _reopen_selection(selection, source, relocated, **(kw | change))
    for wrong in (
        replace(source, sha256="a" * 64),
        replace(source, member="other.gfc" if member else "model.gfc"),
        replace(source, notes=()),
    ):
        with pytest.raises(ValueError):
            _reopen_selection(selection, wrong, relocated, **kw)
    alias = tmp_path / "alias"
    alias.write_bytes(original)
    assert _reopen_selection(selection, source, alias, **kw).source is source
    alias.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    with pytest.raises(ValueError):
        _reopen_selection(selection, source, alias, **kw)

    # Both the direct reader and the selected model can supply evidence.
    attributed = selection.open(
        relocated,
        name="X",
        body="Earth",
        degree=1,
        tide_system=None,
        digest=sha256(raw).hexdigest(),
        zero_degrees=(1,),
    ).source
    assert (
        _reopen_selection(selection, attributed, relocated, **kw).source is attributed
    )
    stale = replace(
        attributed, notes=(*attributed.notes[:-1], "Listing SHA-256 " + "a" * 64)
    )
    with pytest.raises(ValueError):
        _reopen_selection(selection, stale, relocated, **kw)
