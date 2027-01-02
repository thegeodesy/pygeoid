"""Opt-in byte bounds for an already selected coefficient stream."""

from operator import index

from ._coefficient_stream import _CHUNK


class _SourceLimitReader:
    """Limit the expanded bytes consumed from a blocking binary stream.

    Parameters
    ----------
    stream : binary file-like
        Caller-owned, already opened stream supporting size-bounded read
        and readline operations. Its current position is the budget origin.
    byte_limit : int
        Non-negative maximum number of bytes measured after decompression.

    Notes
    -----
    Reading is forward-only: no seek, reset, or underlying handle delegation
    is provided. Each underlying request is at most 64 KiB and the remaining
    budget plus one byte. That lookahead distinguishes exact-limit EOF from
    an oversized source; an oversized read raises ValueError rather than
    returning a truncated result. The extra byte is consumed, never returned;
    after overflow no further non-empty read is permitted. Zero-size reads
    consume nothing and never probe the boundary. The wrapper cannot bound
    an underlying decoder's internal buffering or a returned object's size
    below the requested byte budget. Closing the wrapper, including on
    context exit, does not close the caller's stream.

    Examples
    --------
    >>> from io import BytesIO
    >>> source = BytesIO(b"ab\\ncd")
    >>> with _SourceLimitReader(source, byte_limit=5) as limited:
    ...     assert limited.readline() == b"ab\\n"
    ...     assert limited.read() == b"cd"
    ...     assert limited.read(1) == b""
    >>> source.closed
    False
    """

    def __init__(self, stream, *, byte_limit):
        if type(byte_limit) is not int or byte_limit < 0:
            raise ValueError("Expected a non-negative integer byte limit")
        self._stream = stream
        self._remaining = byte_limit
        self._closed = False
        self._failed = False

    @property
    def remaining(self):
        """Remaining expanded-byte allowance, excluding any lookahead."""
        return self._remaining

    @property
    def closed(self):
        return self._closed

    def close(self):
        self._closed = True

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, *_):
        self.close()

    def _check_open(self):
        if self.closed:
            raise ValueError("I/O operation on closed source reader")

    def _consume(self, size, *, line):
        self._check_open()
        size = index(size)
        if size == 0:
            return b""
        if self._failed:
            raise ValueError("Source byte budget exceeded or stream invalid")
        result = bytearray()
        method = self._stream.readline if line else self._stream.read
        while size < 0 or len(result) < size:
            request = min(_CHUNK, self._remaining + 1)
            if size >= 0:
                request = min(request, size - len(result))
            try:
                chunk = method(request)
            except Exception:
                # A failed decoder may have advanced before raising. Do not
                # allow subsequent reads to proceed with an uncertain budget.
                self._failed = True
                raise
            if not isinstance(chunk, bytes):
                self._failed = True
                raise TypeError("Expected a blocking binary coefficient stream")
            if len(chunk) > request:
                self._failed = True
                raise ValueError("Stream exceeded requested read size")
            if len(chunk) > self._remaining:
                self._remaining = 0
                self._failed = True
                raise ValueError("Expanded source byte budget exceeded")
            if not chunk:
                break
            self._remaining -= len(chunk)
            result.extend(chunk)
            if line and chunk.endswith(b"\n"):
                break
        return bytes(result)

    def read(self, size=-1):
        """Read up to size bytes, or until EOF if size is negative."""
        return self._consume(size, line=False)

    def readline(self, size=-1):
        """Read one binary line, including its ending, within the budget."""
        return self._consume(size, line=True)

    def __iter__(self):
        return self

    def __next__(self):
        line = self.readline()
        if not line:
            raise StopIteration
        return line
