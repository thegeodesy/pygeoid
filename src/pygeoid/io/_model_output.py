"""Stage one local coefficient output without overwriting by default."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

from ._model_destination import _resolve_destination


def _write_model_output(path, producer, *, format=None, member=None, replace=False):
    """Pass a binary stream to producer and publish only on successful return.

    Stage in the destination directory. Hard-link publication is atomic
    and fails if the destination exists; explicit replacement uses rename.
    This is not a durability or multi-file transaction guarantee.
    """
    path = Path(path)
    _, member = _resolve_destination(path, format=format, member=member)

    def encode(stage):
        if member is None:
            producer(stage)
        else:
            with ZipFile(stage, "w") as archive, archive.open(member, "w") as stream:
                producer(stream)

    _publish_output(path, encode, replace=replace)


def _publish_output(path, producer, *, replace):
    """Atomically publish a complete byte stream after its producer returns."""
    if type(replace) is not bool:
        raise ValueError("Expected explicit boolean replacement policy")
    if not replace and os.path.lexists(path):
        raise FileExistsError(path)
    stage = NamedTemporaryFile(dir=path.parent, prefix=".model-", delete=False)
    temporary = Path(stage.name)
    try:
        # Close the staging handle before either publishing or unlinking.
        with stage:
            producer(stage)
        if replace:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
