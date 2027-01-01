import pytest

from pygeoid.io._temporal_tokens import _group_temporal, _temporal_tokens


def test_groups():
    terms = [
        _temporal_tokens(t.split(), errors="no", max_degree=2, location=i)
        for i, t in enumerate(
            [
                "asin 2 1 1 2 0.5",
                "gfct 2 1 3 4 20240229",
                "acos 2 1 5 6 1",
                "trnd 2 1 7 8",
            ]
        )
    ]
    g = _group_temporal(terms)
    assert g[(2, 1)][("gfct", None)]["location"] == 1
    assert g[(2, 1)][("asin", 0.5)]["C"] == 1
    for bad in (terms[:1], terms + [terms[0]]):
        with pytest.raises(ValueError):
            _group_temporal(bad)
    with pytest.raises(ValueError):
        _group_temporal(terms, static=[(2, 1)])


def test_group_decoded_legacy_terms():
    def term(row):
        return _temporal_tokens(
            row.split(), errors="calibrated_and_formal", max_degree=2, location=4
        )

    base = term("gfct 2 1 3 4 5 6 7 8 20240229")
    legacy = term("dot 2 1 0 0 1 2 3 4")
    group = _group_temporal([legacy, base])[2, 1]
    assert group["trnd", None]["errors"] == {"calibrated": (1, 2), "formal": (3, 4)}
    for row in ["trnd 2 1 0 0 1 2 3 4", "acos 2 1 1 1 1 2 3 4 1"]:
        with pytest.raises(ValueError):
            _group_temporal([base, legacy, term(row)])
