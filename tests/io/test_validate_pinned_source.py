from dataclasses import replace
from hashlib import sha256
from zipfile import ZipFile

import pytest
from thegeodesy.data import DatasetFile

from pygeoid.io._catalogue import Dataset
from pygeoid.io._pinned_source import _pinned_source


def test_open(tmp_path):
    p = tmp_path / "model.gfc"
    raw = b"modelname X\nproduct_type gravity_field\nearth_gravity_constant 4e14\nradius 6e6\nmax_degree 0\nerrors no\nend_of_head\ngfc 0 0 1 0\n"
    p.write_bytes(raw)
    url = "https://one.invalid/list"
    f = DatasetFile(
        "m",
        "v1",
        "model.gfc",
        len(raw),
        sha256(raw).hexdigest(),
        "https://one.invalid/model.gfc",
    )
    d = Dataset(
        "test",
        f,
        "gravity",
        "description",
        "P",
        "citation",
        "terms",
        "digest",
        "2026-12-31",
    )
    kw = dict(
        frame="F",
        zero_degrees=(),
        source_limit=1000,
        content_limit=1000,
        requested=url,
        final=url,
        history=[url],
        approved_origins=set(),
        entries=[("M", "gfc", None, d)],
        model="M",
        edition="v1",
        representation="gfc",
        provider="P",
    )
    kw.update(
        name="X",
        body="Earth",
        degree=0,
        tide_system=None,
        digest=sha256(raw).hexdigest(),
    )
    html = '<a href="model.gfc">M</a>'
    listed, model = _pinned_source(html, p, **kw)
    assert (
        listed.dataset == d and model.frame == "F" and model.coefficients.cosine[0] == 1
    )
    assert model.source.sha256 == sha256(raw).hexdigest()
    with pytest.raises(ValueError):
        _pinned_source(html + html, p, **kw)
    for change in (
        dict(name="M"),
        dict(body="Moon"),
        dict(degree=1),
        dict(tide_system="zero-tide"),
        dict(digest="0" * 64),
    ):
        with pytest.raises(ValueError):
            _pinned_source(html, p, **(kw | change))
    alias = tmp_path / "renamed"
    alias.write_bytes(raw)
    assert _pinned_source(html, alias, **kw)[1].source.file == "renamed"
    p.write_bytes(raw.replace(b"0 0 1 0", b"0 0 2 0"))
    with pytest.raises((ValueError, OSError)):
        _pinned_source(html, p, **kw)

    path = tmp_path / "local.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr("model.gfc", raw)
        archive.writestr("other.gfc", b"not selected")
    digest = sha256(path.read_bytes()).hexdigest()
    pinned = replace(
        d,
        file=replace(
            f,
            filename="model.zip",
            url="https://one.invalid/model.zip",
            size=path.stat().st_size,
            sha256=digest,
        ),
    )
    requested = "https://one.invalid/start"
    kw.update(
        requested=requested,
        history=[requested, url],
        member="model.gfc",
        entries=[("M", "zip", "model.gfc", pinned)],
        representation="zip",
    )
    listed, selected = _pinned_source('<a href="model.zip">M</a>', path, **kw)
    assert listed.requested == requested and listed.final == url
    assert listed.dataset == pinned and selected.source.sha256 == digest
    assert selected.source.member == listed.member == "model.gfc"
    assert (
        selected.source.notes[-1] == f"Selected content SHA-256 {model.source.sha256}"
    )
    assert selected.coefficients.cosine.tolist() == model.coefficients.cosine.tolist()
    for invalid in (False, 0.0):
        with pytest.raises(ValueError):
            _pinned_source(
                '<a href="model.zip">M</a>', path, **(kw | dict(degree=invalid))
            )
