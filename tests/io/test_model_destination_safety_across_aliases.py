"""Verify the existing atomic writer on local synthetic file aliases."""

import errno

import pytest

from pygeoid.models import GlobalGravityModel

RAW = b"""modelname X
product_type gravity_field
earth_gravity_constant 4e14
radius 6e6
max_degree 0
errors no
end_of_head
gfc 0 0 1 0
"""


def _fixture(tmp_path):
    source = tmp_path / "original.gfc"
    source.write_bytes(RAW)
    return source, GlobalGravityModel.from_file(source)


@pytest.mark.parametrize("kind", ["source", "hard", "symbolic"])
def test_no_overwrite_source_and_aliases(tmp_path, kind):
    source, model = _fixture(tmp_path)
    alias = source if kind == "source" else tmp_path / "alias.gfc"
    try:
        if kind == "hard":
            alias.hardlink_to(source)
        elif kind == "symbolic":
            alias.symlink_to(source)
    except OSError as exc:
        if exc.errno in (errno.ENOSYS, errno.EOPNOTSUPP, errno.EPERM):
            pytest.skip(f"{kind} links unavailable: {exc}")
        raise
    with pytest.raises(FileExistsError):
        model.to_file(alias)
    assert source.read_bytes() == alias.read_bytes() == RAW
    if kind != "source":
        # Documented explicit replacement changes the directory entry, not
        # the linked original source inode. No unexpected in-place write.
        model.to_file(alias, overwrite=True)
        assert source.read_bytes() == RAW
        assert not alias.samefile(source)
        assert GlobalGravityModel.from_file(alias).coefficients.cosine[0] == 1


def test_multi_suffix_requires_explicit_format(tmp_path):
    source, model = _fixture(tmp_path)
    ambiguous = tmp_path / "original.gfc.txt"
    ambiguous.write_bytes(b"previous")
    with pytest.raises(ValueError, match="infer"):
        model.to_file(ambiguous, overwrite=True)
    assert ambiguous.read_bytes() == b"previous"
    assert source.read_bytes() == RAW
    model.to_file(ambiguous, format="icgem", overwrite=True)
    assert GlobalGravityModel.from_file(ambiguous).coefficients.cosine[0] == 1
    with pytest.raises(ValueError, match="container"):
        model.to_file(tmp_path / "original.gfc.gz", format="icgem")
    assert source.read_bytes() == RAW
