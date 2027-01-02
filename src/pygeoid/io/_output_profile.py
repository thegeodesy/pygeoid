"""Pure coefficient writer-family and destination compatibility policy."""

from collections.abc import Callable
from enum import Enum
from typing import NamedTuple

from pygeoid.models import GlobalGravityModel, TemporalGravityModel

from ._constituent_output import _encode_ocean_tides
from ._model_destination import _resolve_destination
from ._static_gfc import _encode_static_gfc
from ._temporal_output import _encode_temporal_gfc


class _OutputProduct(Enum):
    """Scientific product declarations for callers holding source records."""

    STATIC_GRAVITY = "static_gravity"
    TEMPORAL_GRAVITY = "temporal_gravity"
    OCEAN_TIDES = "ocean_tides"


class _OutputProfile(NamedTuple):
    product: _OutputProduct
    format: str
    container: str
    member: str | None
    writer: Callable


def _output_profile(product, path, *, format=None, member=None):
    """Resolve a scientific product to an existing coefficient writer family.

    Parameters
    ----------
    product : GlobalGravityModel, TemporalGravityModel or _OutputProduct
        Earth gravity model, or an explicit typed declaration of an Earth
        gravity or ocean-tide product for a caller holding source records.
        A suffix or format alone cannot distinguish static fields,
        temporal series or constituent records.
    path : path-like
        Local output name, not inspected on disk.
    format : str, optional
        Only 'icgem', case-insensitive, is currently supported. If omitted,
        use the existing .gfc suffix policy, including for ZIP members.
    member : str, optional
        Exact safe file member, required for a .zip destination and
        forbidden for a text destination.

    Returns
    -------
    _OutputProfile
        Immutable product, canonical format, 'text' or 'zip' container,
        exact selected member (or None) and existing binary-stream encoder.

    Raises
    ------
    ValueError
        If the product, format or destination is unsupported or ambiguous.

    Notes
    -----
    This selects a writer family, not an encoding of a model. The temporal
    and constituent encoders expect validated source record inputs rather
    than scientific model instances. The caller must prepare those inputs
    and invoke the selected encoder with its own keyword policies. All
    substantive metadata and scientific validation remain with the writer.
    No files are opened and no registry or model is modified.

    Examples
    --------
    >>> plan = _output_profile(_OutputProduct.TEMPORAL_GRAVITY, "series.ZIP",
    ...                        member="nested/series.GFC")
    >>> plan.format, plan.container, plan.member
    ('icgem', 'zip', 'nested/series.GFC')
    >>> plan.writer is _encode_temporal_gfc
    True
    """
    if isinstance(product, (GlobalGravityModel, TemporalGravityModel)):
        if product.body != "Earth":
            raise ValueError("Unsupported central body for ICGEM output")
        product = (
            _OutputProduct.STATIC_GRAVITY
            if isinstance(product, GlobalGravityModel)
            else _OutputProduct.TEMPORAL_GRAVITY
        )
    if product is _OutputProduct.STATIC_GRAVITY:
        writer = _encode_static_gfc
    elif product is _OutputProduct.TEMPORAL_GRAVITY:
        writer = _encode_temporal_gfc
    elif product is _OutputProduct.OCEAN_TIDES:
        writer = _encode_ocean_tides
    else:
        raise ValueError("Unsupported scientific output product")
    resolved, selected = _resolve_destination(path, format=format, member=member)
    return _OutputProfile(
        product, resolved, "text" if selected is None else "zip", selected, writer
    )
