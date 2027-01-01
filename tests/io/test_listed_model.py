import pytest
from thegeodesy.data import DatasetFile

from pygeoid.io._catalogue import Dataset
from pygeoid.io._listed_model import _listed_model


def test_redirect():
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
    assert _listed_model(html, **kw) == (start, final, d, None)
    for change in (
        dict(approved_origins=set()),
        dict(history=(start,)),
        dict(history=(start, start, final)),
        dict(history=(start, "https://one.invalid/%6Cist", final)),
        dict(history=(start, "https://one.invalid/temp/../list", final)),
        dict(history=(start, "https://two.invalid:0/", final)),
        dict(history=(start, "http://one.invalid/list2", final)),
        dict(history=(start, "https://x:y@two.invalid/a", final)),
    ):
        with pytest.raises(ValueError):
            _listed_model(html, **(kw | change))
    with pytest.raises(ValueError, match="exact approved"):
        _listed_model(html + html, **kw)
