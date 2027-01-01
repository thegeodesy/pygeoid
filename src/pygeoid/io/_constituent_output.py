"""Canonical constituent and Love number text with exact meaningful lexemes."""

from numbers import Integral

from ._amplitude_phase import _amplitude_phase
from ._constituent_pairs import _constituent_pairs
from ._icgem import _integer, _number
from ._tide_fields import _tide_fields


def _constituent_output(tokens, *, errors, max_degree):
    """Validate then canonicalise whitespace only, retaining decimal lexemes."""
    raw = tuple(tokens)
    if not raw or any(
        not isinstance(x, str)
        or not x.isascii()
        or not x
        or any(c.isspace() for c in x)
        for x in raw
    ):
        raise ValueError("Invalid scalar record token")
    if raw[0] == "lovnr":
        if (
            not isinstance(max_degree, Integral)
            or isinstance(max_degree, bool)
            or max_degree < 0
        ):
            raise ValueError("Invalid maximum degree")
        f = _tide_fields(raw, errors=errors)
        if _integer(f["degree"]) > max_degree:
            raise ValueError("Love degree outside band")
        _number(f["love_number"])
    else:
        width = 7 if errors == "no" else 9
        if len(raw) != width:
            raise ValueError("Unrepresentable trailing record metadata")
        validate = (
            _amplitude_phase if raw[0] in ("oap", "aap", "cap") else _constituent_pairs
        )
        validate([(0, raw)], errors=errors, max_degree=max_degree)
    return " ".join(raw) + "\n"


def _encode_ocean_tides(declarations, records, stream, *, order):
    """Write a complete canonical ASCII ICGEM ocean/atmosphere tide stream.

    Supply header declarations and data as iterables of token sequences.
    The caller supplies every known header declaration; optional omissions
    remain omitted. No unknown keys, trailing metadata or control
    characters can be represented. The 'input' order policy preserves the
    provided header and data order; 'canonical' uses the defined header
    keyword order, Love numbers by degree, then constituents by degree,
    order, textual Doodson identifier, direction and record family.
    Mixed CS and AP evidence is retained independently, even for the same
    constituent, with no conversion, phase wrapping or error inference.

    Validate all declarations, lines and within-family identities before
    writing any bytes to the supplied binary stream. This preflight is not
    an atomic filesystem publication policy.
    """
    from ._tide_header import _tide_header

    if order not in ("input", "canonical"):
        raise ValueError("Explicit tide record order policy required")
    header_keys = (
        "product_type",
        "modelname",
        "earth_gravity_constant",
        "radius",
        "max_degree",
        "errors",
        "norm",
        "water_density",
    )

    def checked(rows):
        result = []
        for row in rows:
            if isinstance(row, str | bytes):
                raise ValueError("Expected token sequence")
            raw = tuple(row)
            if not raw or any(
                not isinstance(t, str)
                or not t.isascii()
                or not t.isprintable()
                or not t
                or any(c.isspace() for c in t)
                for t in raw
            ):
                raise ValueError("Invalid tide token")
            if len(" ".join(raw)) + 1 > 65536:
                raise ValueError("Excessive tide record length")
            result.append(raw)
        return result

    header = checked(declarations)
    body = checked(records)
    if any(len(row) != 2 or row[0] not in header_keys for row in header):
        raise ValueError("Unrepresentable tide declaration")
    love = [row for row in body if row[0] == "lovnr"]
    info = _tide_header(header, love)
    errors, degree = info["errors"], info["degree"]
    # Validate exact per-line arity and lexemes before batch identity checks.
    lines = [_constituent_output(row, errors=errors, max_degree=degree) for row in body]
    cs = [(i, row) for i, row in enumerate(body) if row[0] in ("ocs", "acs", "ccs")]
    ap = [(i, row) for i, row in enumerate(body) if row[0] in ("oap", "aap", "cap")]
    _constituent_pairs(cs, errors=errors, max_degree=degree)
    _amplitude_phase(ap, errors=errors, max_degree=degree)

    if order == "canonical":
        header.sort(key=lambda row: header_keys.index(row[0]))

        def data_key(i):
            row = body[i]
            if row[0] == "lovnr":
                return (0, _integer(row[1]))
            return (1, _integer(row[1]), _integer(row[2]), row[4], row[3], row[0])

        lines = [lines[i] for i in sorted(range(len(body)), key=data_key)]
    text = "begin_of_head\n" + "".join(" ".join(row) + "\n" for row in header)
    text += "end_of_head\n" + "".join(lines)
    stream.write(text.encode("ascii"))
