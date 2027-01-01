"""Private composition of static GFC encoding and local publication."""

from pygeoid.models import GlobalGravityModel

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


def _export_model(model, path, *, format, member, overwrite):
    """Allow only fresh file identity when writing through either public API."""
    if not isinstance(model, GlobalGravityModel):
        raise TypeError("Expected a global gravity model")
    if model.frame is not None:
        raise ValueError("Unrepresentable frame metadata")
    return _static_export(
        model, path, format=format, member=member, overwrite=overwrite, metadata="omit"
    )


def write_icgem(model, path, *, member=None, overwrite=False):
    """Write a complete static Earth gravity model in canonical ICGEM format.

    Parameters
    ----------
    model : GlobalGravityModel
        Complete supported field, with no unrepresentable frame or notes.
    path : path-like
        Local destination. Use a .zip suffix to write an archive.
    member : str, optional
        Exact safe file name, required only for ZIP output.
    overwrite : bool, optional
        Atomically replace an existing output, default False.

    Raises
    ------
    FileExistsError
        If the destination exists and replacement was not requested.
    ValueError
        For unsupported coefficients, metadata or destination options.

    Notes
    -----
    Write fully normalised Earth coefficients from degree zero to at
    most 2190, including formal or calibrated standard errors if given.
    GM is in m³/s² and the expansion radius in metres. File identity,
    original spelling and comments are replaced on output. The model is
    unchanged. Frames, notes about inactive errors and omitted support
    cannot be represented and are refused. See the 2023 ICGEM format,
    https://icgem.gfz.de/docs/ICGEM-Format-2023.pdf, pp. 1–4.

    Examples
    --------
    >>> from pathlib import Path
    >>> from tempfile import TemporaryDirectory
    >>> from thegeodesy import u
    >>> from thegeodesy.numerics import Harmonics
    >>> from pygeoid.models import GlobalGravityModel
    >>> from pygeoid.io import read_icgem, write_icgem
    >>> model = GlobalGravityModel(name="Small", body="Earth", tide_system=None,
    ...     gm=3.986e14*u.m**3/u.s**2, radius=6378137*u.m,
    ...     coefficients=Harmonics([1], [0]))
    >>> with TemporaryDirectory() as directory:
    ...     path = Path(directory) / "small.zip"
    ...     write_icgem(model, path, member="small.gfc")
    ...     copy = read_icgem(path, member="small.gfc")
    >>> copy.coefficients.cosine.tolist()
    [1.0]
    """
    return _export_model(
        model, path, format="icgem", member=member, overwrite=overwrite
    )
