from dataclasses import FrozenInstanceError
from hashlib import sha256

import pytest
from thegeodesy.data import DatasetFile

from pygeoid.io import GlobalModelSelection
from pygeoid.io._catalogue import Dataset


def test_explicit_selection():
    start = "https://one.invalid/list"
    final = "https://two.invalid/path/list"
    f = DatasetFile("m", "v1", "x", 1, "a" * 64, "https://two.invalid/path/model.gfc")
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
        requested=start,
        final=final,
        history=(start, final),
        approved_origins={("https", "two.invalid", 443)},
        entries=[("M", "gfc", None, d)],
        model="M",
        edition="v1",
        representation="gfc",
        provider="P",
    )
    html = '<a href="model.gfc">untrusted title</a>'
    kw.update(catalogue_id="m", sha256="a" * 64)
    result = GlobalModelSelection.from_listing(html, **kw)
    assert (result.requested, result.final, result.dataset, result.member) == (
        start,
        final,
        d,
        None,
    )
    assert result.listing_sha256 == sha256(html.encode("utf-8")).hexdigest()

    with pytest.raises(FrozenInstanceError):
        result.model = "other"
    for change in (
        dict(approved_origins=set()),
        dict(catalogue_id="old"),
        dict(edition="v2"),
        dict(sha256="b" * 64),
        dict(history=(start,)),
        dict(history=(start, start, final)),
        dict(history=(start, "https://one.invalid/%6Cist", final)),
        dict(history=(start, "https://one.invalid/temp/../list", final)),
        dict(history=(start, "https://two.invalid:0/", final)),
        dict(history=(start, "http://one.invalid/list2", final)),
        dict(history=(start, "https://x:y@two.invalid/a", final)),
    ):
        with pytest.raises(ValueError):
            GlobalModelSelection.from_listing(html, **(kw | change))
    with pytest.raises(ValueError, match="exact approved"):
        GlobalModelSelection.from_listing(html + html, **kw)
