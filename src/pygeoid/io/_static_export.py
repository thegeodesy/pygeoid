"""Private composition of static GFC encoding and local publication."""

from ._model_output import _write_model_output
from ._static_gfc import _encode_static_gfc


def _static_export(model, path, *, format=None, member=None, overwrite=False, metadata):
    """Write one complete supported model, with explicit metadata policy."""
    return _write_model_output(
        path,
        lambda stream: _encode_static_gfc(model, stream, metadata=metadata),
        format=format,
        member=member,
        replace=overwrite,
    )
