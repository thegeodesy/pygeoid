"""Validate canonical tide exchange without merging constituent families."""

from decimal import Decimal, DecimalException
from fractions import Fraction
from hashlib import sha256
from math import isclose
from typing import NamedTuple

from thegeodesy import u
from thegeodesy.metrology import magnitude_in

from ._amplitude_phase import _amplitude_phase
from ._constituent_output import _encode_ocean_tides
from ._constituent_pairs import _constituent_pairs
from ._icgem import _integer, _number
from ._polar_records import _combined_tide_records, _TideInspection
from ._tide_header import _tide_header


class _TideRoundTrip(NamedTuple):
    inspection: _TideInspection
    phase_residuals: dict
    changed_lexemes: tuple


class _DigestSink:
    def __init__(self):
        self.digest = sha256()

    def write(self, data):
        self.digest.update(data)
        return len(data)


def _tokens(rows):
    result = []
    for row in rows:
        if isinstance(row, str | bytes):
            raise ValueError("Expected a token sequence, not a text line")
        result.append(tuple(row))
    return result


def _decimal(token):
    try:
        value = Decimal(token.replace("D", "E").replace("d", "e"))
    except (DecimalException, AttributeError, ValueError) as exc:
        raise ValueError("Invalid tide decimal") from exc
    if not value.is_finite():
        raise ValueError("Nonfinite tide decimal")
    return value


def _period_value(token):
    if not isinstance(token, str):
        raise ValueError("Supply the cycle and tolerance as decimal strings")
    # Keep the same finite numeric profile as the record reader.
    _number(token)
    return Fraction(_decimal(token))


def _phase_period(unit, cycle):
    if not isinstance(unit, str) or not unit.strip():
        raise ValueError("Expected declared angular phase unit")
    try:
        angle = u.Unit(unit)
        magnitude_in(1 * angle, u.rad)
        turns = float(magnitude_in(1 * u.turn, angle))
    except (AttributeError, ValueError, TypeError) as exc:
        raise ValueError("Expected declared angular phase unit") from exc
    # A whole-number cycle is exact (degrees, turns, arc minutes, etc.).
    # For an irrational conversion such as radians, the supplied decimal
    # approximates the physical cycle; accept only its rounding envelope.
    if turns.is_integer():
        match = cycle == int(turns)
    else:
        match = isclose(float(cycle), turns, rel_tol=4e-16, abs_tol=0)
    if not match:
        raise ValueError("Phase cycle inconsistent with declared angular unit")


def _tide_roundtrip(
    declarations,
    records,
    index,
    *,
    amplitude_unit,
    phase_unit,
    phase_cycle,
    phase_atol="0",
):
    """Validate a selected canonical tide member against its intended tokens.

    Parameters
    ----------
    declarations, records : iterable of token sequences
        Original inputs to the canonical writer, before any reordering.
        The record families, signs and Doodson lexemes retain their own
        identities. No CS/AP conversions are attempted.
    index : _RecordIndex
        Open bounded record index of the written file or selected ZIP
        member, acquired from the existing reader.
    amplitude_unit, phase_unit : str
        Explicit source polar unit declarations, as for the mixed reader.
        The caller must supply the same units used by the exported values.
    phase_cycle, phase_atol : str
        Positive cycle and nonnegative absolute phase tolerance as
        finite decimal strings in that declared phase unit. For example,
        degrees use "360" and exact modulo equality uses "0".
        The caller declares the period; its agreement with one turn in
        the stated angular unit is checked. Tolerance must be less than
        half a cycle.

    Returns
    -------
    _TideRoundTrip
        Read-back mixed inspection, signed replay-minus-original phase
        residuals (exact rational numbers reduced modulo the declared
        cycle, or None for zero-amplitude rows), and original/replayed
        token tuples for any changed lexemes, keyed by constituent or
        Love-number identity. An empty changed_lexemes tuple indicates
        identical tokens, independently of order.

    Raises
    ------
    ValueError
        For inconsistent declarations, incomplete or ambiguous records,
        changed channel values, uncertainties, frequency labels, phase
        outside tolerance or data not representable by the canonical writer.

    Notes
    -----
    C/S, amplitudes, errors and Love numbers compare as exact decimal
    values; comparing only binary64 could hide a changed printed digit.
    Doodson identifiers compare as original strings, not numbers. A
    nonzero amplitude has a circular phase; at zero amplitude the phase
    is undefined, but its original token and uncertainty are still
    retained. No frequency model, polar conversion or physical tide
    interpretation is inferred. The output member must be canonical
    ASCII in either existing writer order policy; its enclosing archive
    is not rewritten. This validates selected content, not source-byte
    replay or provenance authenticity. For an approximate decimal cycle
    such as one specified in radians, the caller must choose a phase
    tolerance covering its period and printing uncertainty.

    Examples
    --------
    >>> from io import BytesIO
    >>> from pathlib import Path
    >>> from tempfile import TemporaryDirectory
    >>> from ._record_index import _record_index
    >>> h = [s.split() for s in ("product_type ocean_tides", "modelname T",
    ...     "earth_gravity_constant 4e14", "radius 6e6", "max_degree 2",
    ...     "errors no")]
    >>> rows = [["oap", "2", "0", "pro", "001.234", "0", "360"]]
    >>> buf = BytesIO()
    >>> _encode_ocean_tides(h, rows, buf, order="canonical")
    >>> with TemporaryDirectory() as tmp:
    ...     file = Path(tmp) / "tide"
    ...     _ = file.write_bytes(buf.getvalue())
    ...     with _record_index(file, source_limit=1000, content_limit=1000,
    ...                        line_limit=100, index_limit=1000) as idx:
    ...         out = _tide_roundtrip(h, rows, idx, amplitude_unit="m",
    ...             phase_unit="degree", phase_cycle="360")
    >>> out.phase_residuals["oap", 2, 0, "pro", "001.234"] is None
    True
    >>> out.changed_lexemes
    ()
    """
    cycle, atol = map(_period_value, (phase_cycle, phase_atol))
    if cycle <= 0 or not 0 <= atol < cycle / 2:
        raise ValueError("Invalid phase cycle or circular tolerance")
    _phase_period(phase_unit, cycle)
    header = _tokens(declarations)
    body = _tokens(records)
    # Validate expected input with exactly the canonical writer's profile.
    _encode_ocean_tides(header, body, _DigestSink(), order="input")
    love = [raw for raw in body if raw[0] == "lovnr"]
    expected_header = _tide_header(header, love)
    errors, degree = expected_header["errors"], expected_header["degree"]
    expected_cs = _constituent_pairs(
        [(i, raw) for i, raw in enumerate(body) if raw[0].endswith("cs")],
        errors=errors,
        max_degree=degree,
    )
    expected_ap = _amplitude_phase(
        [(i, raw) for i, raw in enumerate(body) if raw[0].endswith("ap")],
        errors=errors,
        max_degree=degree,
    )

    actual = _combined_tide_records(
        index, amplitude_unit=amplitude_unit, phase_unit=phase_unit
    )
    if actual.opaque or actual.header["declared"] != expected_header["declared"]:
        raise ValueError("Changed or unrepresentable tide declarations or records")
    # Re-encode the *read-back* tokens in their actual order. The content
    # digest must match the selected member. This rejects trailing metadata,
    # repeated header markers or noncanonical framing lost by inspection.
    located = list(actual.header["love_records"])
    located.extend(
        (row["location"], row["raw"])
        for group in (actual.cs, actual.amplitude_phase)
        for row in group.values()
    )
    sink = _DigestSink()
    _encode_ocean_tides(
        actual.header["declared"].items(),
        [raw for _, raw in sorted(located)],
        sink,
        order="input",
    )
    if sink.digest.hexdigest() != actual.source[1]:
        raise ValueError("Read-back member is not canonical tide text")

    changed = []
    phases = {}

    def lexemes(key, wanted, read):
        if wanted != read:
            changed.append((key, wanted, read))

    def same_values(key, wanted, read):
        if tuple(map(_decimal, wanted)) != tuple(map(_decimal, read)):
            raise ValueError(f"Changed tide channels or errors: {key!r}")

    wanted_love = {_integer(raw[1]): raw for raw in love}
    read_love = {_integer(raw[1]): raw for _, raw in actual.header["love_records"]}
    if wanted_love.keys() != read_love.keys():
        raise ValueError("Changed Love-number degree support")
    for n, raw in wanted_love.items():
        key = ("lovnr", n)
        same_values(key, raw[2:], read_love[n][2:])
        lexemes(key, raw, read_love[n])

    for expected, read in (
        (expected_cs, actual.cs),
        (expected_ap, actual.amplitude_phase),
    ):
        if expected.keys() != read.keys():
            raise ValueError("Changed constituent family or frequency identity")
        for key, row in expected.items():
            a, b = row["raw"], read[key]["raw"]
            if key[0].endswith("cs"):
                same_values(key, a[5:], b[5:])
            else:
                same_values(key, (a[5], *a[7:]), (b[5], *b[7:]))
                if _decimal(a[5]) == 0:
                    phases[key] = None
                else:
                    # No binary64 phase reduction, and no intermediate
                    # Decimal context rounding even for many cycles.
                    delta = Fraction(_decimal(b[6])) - Fraction(_decimal(a[6]))
                    delta %= cycle
                    if delta > cycle / 2:
                        delta -= cycle
                    if abs(delta) > atol:
                        raise ValueError(f"Changed circular tide phase: {key!r}")
                    phases[key] = delta
            lexemes(key, a, b)
    return _TideRoundTrip(actual, phases, tuple(changed))
