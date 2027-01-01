import numpy as np
import pytest

from pygeoid.io._segmented_tokens import _segmented_tokens


def test_segment():
    rows = [
        (i, x.split())
        for i, x in enumerate(
            [
                "gfct 2 1 1 2 20240228.0000 20240229.1200",
                "gfct 2 1 3 4 20240229.1200 20240301.0000",
                "asin 2 1 1 0 20240229.1200 20240301.0000 1",
            ]
        )
    ]
    kw = dict(errors="no", max_degree=2, instant="20240229.1200")
    out = _segmented_tokens(rows, **kw)
    assert out[(2, 1)][("gfct", None)]["values"] == (3, 4)
    assert out[(2, 1)][("asin", 1.0)]["location"] == 2
    assert (
        _segmented_tokens(rows, **(kw | {"instant": "20240301.0000"}))[(2, 1)] is None
    )
    with pytest.raises(ValueError):
        _segmented_tokens(rows[2:], **kw)


@pytest.mark.parametrize(
    "degree, row", [(np.nan, "gfct 2 0 1 0 20240229.0000 20240301.0000"), (2, "")]
)
def test_invalid_declaration_or_empty_row(degree, row):
    with pytest.raises(ValueError):
        _segmented_tokens(
            [(1, row.split())], errors="no", max_degree=degree, instant="20240229.1200"
        )
