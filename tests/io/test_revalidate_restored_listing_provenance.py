from dataclasses import replace
from hashlib import sha256
from zipfile import ZipFile

import pytest
from thegeodesy.data import DatasetFile

from pygeoid.io import GlobalModelSelection
from pygeoid.io._catalogue import Dataset


def test_revalidate_saved_selection_and_offline_open(tmp_path):
    start, end = "https://one.invalid/catalogue", "https://two.invalid/models/list"
    content = (
        b"product_type gravity_field\nmodelname Example\n"
        b"earth_gravity_constant 4\nradius 2\nmax_degree 0\n"
        b"errors no\nnorm fully_normalized\ntide_system zero_tide\n"
        b"end_of_head\ngfc 0 0 1 0\n"
    )
    path = tmp_path / "m.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr("m.gfc", content)
    raw = path.read_bytes()
    f = DatasetFile(
        "example",
        "v1",
        "zip",
        len(raw),
        sha256(raw).hexdigest(),
        "https://two.invalid/models/v1.zip",
    )
    d = Dataset(
        "test",
        f,
        "gravity",
        "Description",
        "P",
        "Citation",
        "Terms",
        "digest",
        "2026-12-31",
    )
    e = replace(
        d,
        file=replace(
            f, edition="v2", url="https://two.invalid/models/v2.zip", sha256="a" * 64
        ),
    )
    one = ("Example", "zip", "m.gfc", d)
    two = ("Example", "zip", "m.gfc", e)
    history = (start, end)
    approvals = {("https", "two.invalid", 443)}
    html = '<a href="v1.zip">Édition 1</a>'
    html2 = '<a href="v2.zip">Édition 2</a>'
    common = dict(
        requested=start,
        final=end,
        history=history,
        approved_origins=approvals,
        entries=[one, two],
        model="Example",
        representation="zip",
        catalogue_id="example",
        member="m.gfc",
    )
    selected = GlobalModelSelection.from_listing(
        html,
        edition="v1",
        sha256=f.sha256,
        **common,
    )
    second = GlobalModelSelection.from_listing(
        html2,
        edition="v2",
        sha256=e.file.sha256,
        **common,
    )
    kw = dict(history=history, approved_origins=approvals, entries=[two, one])
    assert selected.revalidate_listing(html, **kw) is selected
    assert second.revalidate_listing(html2, **kw) is second
    for change in (
        dict(entries=[two]),
        dict(entries=[one, one, two]),
        dict(entries=[("Example", "zip", "m.gfc", replace(d, citation="Changed"))]),
        dict(entries=[("Example", "zip", "other.gfc", d)]),
        dict(history=(start, "https://one.invalid/intermediate", end)),
        dict(approved_origins=set()),
    ):
        with pytest.raises(ValueError):
            selected.revalidate_listing(html, **(kw | change))
    with pytest.raises(ValueError, match="digest"):
        selected.revalidate_listing(html2, **kw)
    with pytest.raises(ValueError, match="digest"):
        selected.revalidate_listing(html.replace("É", "E"), **kw)
    # Each original selection is valid, but the first digest cannot validate
    # the descriptor of the second edition and vice versa.
    for mixed, text in (
        (replace(selected, dataset=second.dataset), html),
        (replace(second, listing_sha256=selected.listing_sha256), html),
        (replace(selected, member="other.gfc"), html),
    ):
        with pytest.raises(ValueError):
            mixed.revalidate_listing(text, **kw)

    moved = tmp_path / "relocated.bin"
    path.rename(moved)
    model = selected.open(
        moved,
        name="Example",
        body="Earth",
        degree=0,
        tide_system="zero-tide",
        digest=sha256(content).hexdigest(),
    )
    assert model.name == "Example"
    assert model.coefficients.cosine[0] == 1
    moved.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    with pytest.raises(ValueError):
        selected.open(
            moved,
            name="Example",
            body="Earth",
            degree=0,
            tide_system="zero-tide",
            digest=sha256(content).hexdigest(),
        )
