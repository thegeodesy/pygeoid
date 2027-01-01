"""Pinned source inspection and byte-preserving copy, not model export."""

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from ._coefficient_replay import _coefficient_replay
from ._record_index import _record_index


@dataclass(frozen=True, slots=True, init=False)
class SourceCopy:
    """Inspect and copy one locally pinned coefficient source member.

    Parameters
    ----------
    path : path-like
        Local plain coefficient file or ZIP archive. Retain the absolute
        source path, without following a symbolic link to another name.
    member : str, optional
        Exact selected file member for a ZIP, otherwise None.
    source_limit, content_limit, line_limit, index_limit : int
        Explicit positive byte budgets for source, uncompressed member,
        physical line and packed index offsets.

    Attributes
    ----------
    source_sha256, content_sha256 : str
        SHA-256 hex digests of the original container and selected member.
        For a plain source these are equal.
    line_count : int
        Number of physical lines, including a final unterminated line.

    Notes
    -----
    Capture identity from a verified bounded index. The object holds no
    open file or coefficient arrays. Each open or replay verifies a new
    snapshot against that identity before returning an index or publishing
    output. A changed or missing source therefore cannot silently supply
    different bytes. SHA-256 proves byte identity, not scientific validity;
    no coefficient interpretation or model conversion is performed.

    Examples
    --------
    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as directory:
    ...     source = Path(directory) / "original.gfc"
    ...     output = Path(directory) / "copy.gfc"
    ...     _ = source.write_bytes(b"gfc 0 0 1D-9999 0")
    ...     copy = SourceCopy(source, source_limit=100, content_limit=100,
    ...                       line_limit=100, index_limit=100)
    ...     with copy.open() as index:
    ...         assert index.line(0).raw == source.read_bytes()
    ...     _ = copy.replay(output)
    ...     assert source.read_bytes() == output.read_bytes()
    """

    path: Path
    member: str | None
    source_sha256: str
    content_sha256: str
    line_count: int
    source_limit: int
    content_limit: int
    line_limit: int
    index_limit: int

    def __init__(
        self, path, *, member=None, source_limit, content_limit, line_limit, index_limit
    ):
        path = Path(path).absolute()
        options = dict(
            member=member,
            source_limit=source_limit,
            content_limit=content_limit,
            line_limit=line_limit,
            index_limit=index_limit,
        )
        with _record_index(path, **options) as index:
            attributes = {
                "path": path,
                **options,
                "source_sha256": index.source_digest,
                "content_sha256": index.content_digest,
                "line_count": len(index),
            }
        for key, value in attributes.items():
            object.__setattr__(self, key, value)

    @contextmanager
    def open(self):
        """Yield the bounded, verified record index within a context.

        Original physical lines, token byte spans and endings are accessible
        until context exit. A source replacement after opening cannot
        change the already verified snapshot.
        """
        with _record_index(
            self.path,
            member=self.member,
            source_limit=self.source_limit,
            content_limit=self.content_limit,
            line_limit=self.line_limit,
            index_limit=self.index_limit,
        ) as index:
            if (index.source_digest, index.content_digest, index.member) != (
                self.source_sha256,
                self.content_sha256,
                self.member,
            ):
                raise ValueError("Pinned source digest mismatch")
            yield index

    def replay(
        self,
        destination,
        *,
        member=None,
        format=None,
        overwrite=False,
        exact_archive=False,
    ):
        """Publish verified source bytes, not canonical coefficients.

        Parameters
        ----------
        destination : path-like
            A different local output path.
        member, format : str, optional
            Existing output member and format declarations, using the
            existing destination rules. These do not interpret the bytes.
        overwrite : bool, default False
            Explicit permission for atomic replacement on successful replay.
        exact_archive : bool, default False
            Copy the original complete ZIP, including other members and
            metadata. Requires an originally named member, a ZIP output
            and no new member or format.

        Returns
        -------
        tuple of str or None
            Verified source SHA-256, content SHA-256 and selected member
            name, as returned by the existing replay operation.
        """
        return _coefficient_replay(
            self.path,
            destination,
            source_sha256=self.source_sha256,
            content_sha256=self.content_sha256,
            source_member=self.member,
            member=member,
            format=format,
            overwrite=overwrite,
            exact_archive=exact_archive,
            source_limit=self.source_limit,
            content_limit=self.content_limit,
        )
