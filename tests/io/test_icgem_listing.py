from dataclasses import replace

import pytest
from thegeodesy.data import DatasetFile

from pygeoid.io._catalogue import Dataset
from pygeoid.io._icgem_listing import _reconcile_listing


def test_exact_reconciliation():
    file = DatasetFile(
        "model.X",
        "v1",
        "x.gfc",
        3,
        "a" * 64,
        "https://example.invalid/files/x.gfc?a=1&b=2",
    )
    ds = Dataset(
        "synthetic",
        file,
        "gravity",
        "model",
        "P",
        "citation",
        "terms",
        "digest",
        "2026-12-31",
    )
    kw = dict(
        source_url="https://example.invalid/catalogue/index.html",
        entries=[("X", "gfc", None, ds)],
        model="X",
        edition="v1",
        representation="gfc",
        provider="P",
    )
    anchor = '<DIV><A HREF="../files/x.gfc?a=1&amp;b=2"><b>untrusted</b></A></DIV>'
    assert _reconcile_listing(anchor, **kw) == (ds, None)
    for html in (
        "",
        anchor + anchor,
        anchor.replace("../files", "https://evil.invalid/files"),
    ):
        with pytest.raises(ValueError, match="exact approved"):
            _reconcile_listing(html, **kw)
    with pytest.raises(ValueError, match="edition"):
        _reconcile_listing(anchor, **(kw | {"edition": "v0"}))
    with pytest.raises(ValueError, match="metadata"):
        _reconcile_listing(
            anchor, **(kw | {"entries": [("X", "gfc", None, replace(ds, terms=""))]})
        )
    with pytest.raises(ValueError, match="origin"):
        _reconcile_listing(anchor, **(kw | {"source_url": "https://evil.invalid/"}))
    with pytest.raises(ValueError):
        _reconcile_listing(
            anchor.replace("../files", "https://example.invalid/files"),
            **(kw | {"source_url": "https://example.invalid:0/"}),
        )
    with pytest.raises(ValueError, match="exact approved"):
        _reconcile_listing('<a href="">Empty</a>', **(kw | {"source_url": file.url}))
