from dataclasses import replace
from hashlib import sha256
from zipfile import ZipFile

import pytest
from thegeodesy.data import DatasetFile

from pygeoid.io._catalogue import Dataset
from pygeoid.io._catalogue_model import _catalogue_model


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
    html = '<a href="model.gfc">M</a>'
    listed, model = _catalogue_model(html, p, **kw)
    assert (
        listed.dataset == d and model.frame == "F" and model.coefficients.cosine[0] == 1
    )
    assert model.source.sha256 == sha256(raw).hexdigest()
    with pytest.raises(ValueError):
        _catalogue_model(html + html, p, **kw)
    p.write_bytes(raw.replace(b"0 0 1 0", b"0 0 2 0"))
    with pytest.raises((ValueError, OSError)):
        _catalogue_model(html, p, **kw)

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
    listed, selected = _catalogue_model('<a href="model.zip">M</a>', path, **kw)
    assert listed.requested == requested and listed.final == url
    assert listed.dataset == pinned and selected.source.sha256 == digest
    assert selected.source.member == listed.member == "model.gfc"
    assert (
        selected.source.notes[-1] == f"Selected content SHA-256 {model.source.sha256}"
    )
    assert selected.coefficients.cosine.tolist() == model.coefficients.cosine.tolist()
