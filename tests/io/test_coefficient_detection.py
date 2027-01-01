from io import BytesIO
from zipfile import ZipFile

import pytest

from pygeoid.io._coefficient_probe import (
    _probe_coefficients,
    _resolve_coefficient_format,
)
from pygeoid.io._coefficient_stream import _coefficient_stream
from pygeoid.io._icgem import _decode

HEADER = (
    b"comment modelname wrong\nmodelname S\nproduct_type gravity_field\n"
    b"earth_gravity_constant 4D14\nradius 6D6\nmax_degree 0\n"
    b"errors no\nend_of_head\n"
)
DATA = HEADER + b"gfc 0 0 1D0 0"


@pytest.mark.parametrize("archive", [False, True])
@pytest.mark.parametrize("hint", [None, "ICGEM"])
def test_resolve(tmp_path, archive, hint):
    p = tmp_path / "misleading.dat"
    member = "unusual.txt" if archive else None
    if archive:
        with ZipFile(p, "w") as z:
            z.writestr(member, DATA)
    else:
        p.write_bytes(DATA)
    with _coefficient_stream(
        p, member=member, source_limit=1000, content_limit=1000
    ) as (s, sha, _, m):
        assert (
            _resolve_coefficient_format(s, byte_limit=len(HEADER), format_hint=hint)
            == "icgem"
        )
        assert s.tell() == 0
        assert _decode(s, p, sha, m, None, ()).coefficients.cosine.tolist() == [1.0]
        with pytest.raises(ValueError, match="inconclusive"):
            s.seek(0)
            _resolve_coefficient_format(s, byte_limit=10)


@pytest.mark.parametrize(
    "raw",
    [
        b"unrelated",
        HEADER.replace(b"6D6", b"nan"),
        HEADER.replace(b"4D14", b"0"),
        HEADER.replace(b"errors no", b"errors unknown"),
        HEADER.replace(b"errors no", b"norm invalid\nerrors no"),
        b"X" * 65537 + b"\n" + HEADER,
        HEADER.replace(b"gravity_field", b"ocean_tides"),
        HEADER.replace(b"radius 6D6", b"radius 6D6\nradius 7D6"),
    ],
)
def test_invalid(raw):
    s = BytesIO(b"prefix" + raw)
    s.seek(6)
    assert _probe_coefficients(s, byte_limit=1000, format_hint="icgem") == "icgem"
    with pytest.raises(ValueError):
        _resolve_coefficient_format(s, byte_limit=len(raw) + 1, format_hint="icgem")
    assert s.tell() == 6
