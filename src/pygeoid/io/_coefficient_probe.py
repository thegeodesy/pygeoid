"""Bounded recognition of selected coefficient streams, without decoding."""

from ._icgem import _KEYS, _RECORDS, _REQUIRED


def _probe_coefficients(stream, *, byte_limit, format_hint=None):
    """Return icgem, unrelated, inconclusive or unsupported-product.

    Inspect at most byte_limit bytes from the current position. A supported
    explicit hint selects the decoder but does not validate its input.
    Restore the original seek position even if reading fails.
    """
    if isinstance(byte_limit, bool) or not isinstance(byte_limit, int):
        raise TypeError("Expected an integer byte limit")
    if byte_limit <= 0:
        raise ValueError("Byte limit must be positive")
    if format_hint is not None:
        if not isinstance(format_hint, str) or format_hint.lower() != "icgem":
            raise ValueError("Unsupported coefficient format hint")
        return "icgem"

    origin = stream.tell()
    try:
        remaining = byte_limit
        fields = {}
        malformed = False
        while remaining:
            line = stream.readline(remaining)
            remaining -= len(line)
            if not line:
                return "unrelated"
            if not line.endswith(b"\n") and remaining == 0:
                return "inconclusive"
            # Match the static reader’s treatment of historical Latin-1 files.
            tokens = line.decode("latin-1").split()
            if not tokens:
                continue
            key = tokens[0]
            if key == "begin_of_head":
                fields.clear()
                malformed = False
            elif key == "end_of_head":
                if malformed or not _REQUIRED <= fields.keys():
                    return "unrelated"
                if fields["product_type"] != "gravity_field":
                    return "unsupported-product"
                if fields.get("format", "icgem1.0") not in ("icgem1.0", "icgem2.0"):
                    return "unrelated"
                return "icgem"
            elif key in _KEYS:
                if len(tokens) < 2 or key in fields:
                    malformed = True
                else:
                    fields[key] = tokens[1]
            elif key.lower() in _RECORDS:
                malformed = True
        return "inconclusive"
    finally:
        stream.seek(origin)
