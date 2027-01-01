import pytest

from pygeoid.io._temporal_output import _temporal_output


@pytest.mark.parametrize(
    "version,raw",
    [
        ("icgem1.0", "gfct 2 1 1D-20 -0.0 20200229"),
        ("icgem1.0", "dot 2 1 1 0"),
        ("icgem2.0", "asin 2 1 1.23456789012345 0 20200229.0000 20200301.0000 0.5"),
    ],
)
def test_output(version, raw):
    assert (
        _temporal_output(raw.split(), version=version, errors="no", max_degree=2)
        == raw + "\n"
    )
    with pytest.raises(ValueError):
        _temporal_output(
            (raw + " comment").split(), version=version, errors="no", max_degree=2
        )


@pytest.mark.parametrize(
    "errors, sigmas",
    [
        ("no", ""),
        ("formal", " 1 2"),
        ("calibrated", " 1 2"),
        ("calibrated_and_formal", " 1 2 3 4"),
    ],
)
def test_all_layouts(errors, sigmas):
    for version, dates in [
        ("icgem1.0", " 20200229"),
        ("icgem2.0", " 20200229.0000 20200301.0000"),
    ]:
        row = f"gfct 2 1 -1.1D-17 0{sigmas}{dates}"
        assert (
            _temporal_output(row.split(), version=version, errors=errors, max_degree=2)
            == row + "\n"
        )
        with pytest.raises(ValueError):
            _temporal_output(
                row.replace("20200229", "20190229").split(),
                version=version,
                errors=errors,
                max_degree=2,
            )
