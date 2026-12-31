"""Lossless member-relative coefficient line and token spans."""

import re


def _line_offsets(stream, *, line_limit):
    """Yield (raw line, start, end) from a verified stream.

    Offsets are half-open byte indices, including line endings. A single
    lookahead byte detects overlong lines without reading the whole line.
    """
    if type(line_limit) is not int or line_limit < 1:
        raise ValueError("Expected positive integer line budget")
    start = stream.tell()
    while raw := stream.readline(line_limit + 1):
        if len(raw) > line_limit:
            raise ValueError(f"Line size budget exceeded at byte {start}")
        end = start + len(raw)
        yield raw, start, end
        start = end


def _token_spans(raw, start):
    """Yield (raw token, start, end) using Latin-1 whitespace rules."""
    for match in re.finditer(r"\S+", raw.decode("latin-1")):
        lo, hi = match.span()
        yield raw[lo:hi], start + lo, start + hi
