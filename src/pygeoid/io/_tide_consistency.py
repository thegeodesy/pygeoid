"""Joint pre-export checks for explicitly selected tide load channels."""

from math import isclose, isfinite
from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in

from ._amplitude_phase import _amplitude_phase
from ._constituent_output import _encode_ocean_tides
from ._constituent_pairs import _constituent_pairs
from ._tide_header import _tide_header

_CS = ("ocs", "acs", "ccs")
_AP = ("oap", "aap", "cap")


class _TideProduct(NamedTuple):
    header: dict
    cs: dict
    amplitude_phase: dict
    frequencies: tuple
    load_degrees: tuple[int, ...]
    water_density: u.Quantity | None


class _Discard:
    def write(self, data):
        return len(data)


def _tide_consistency(
    declarations, records, *, load_families, water_density, stream, order
):
    """Validate a declared tide product before writing canonical text.

    Parameters
    ----------
    declarations, records : iterable of token sequences
        Header and constituent/Love-number records in ICGEM 2023 format.
        Doodson identifiers and both representations retain their original
        identities; no phase conversion or frequency model is inferred.
    load_families : sequence of str
        Explicit CS/AP family keywords whose coefficients and errors
        require load Love numbers. An empty sequence requests structural
        export only. A selected degree needs a Love number for a nonzero
        C, S or either error, or a nonzero amplitude or amplitude error.
        Phase and its error alone at zero amplitude cannot activate a row.
        Unused degrees need not have a Love number.
    water_density : pint.Quantity or None
        Independently declared density for comparison to the header in
        kg/m³, or None if there is no independent density declaration.
        Active selected load degrees require explicitly declared header
        density and normalisation; optional omissions remain omissions
        for other products. No default density is used for this check.
    stream : binary file-like
        Destination; no bytes are written until validation succeeds.
    order : {'input', 'canonical'}
        Existing canonical writer order policy.

    Returns
    -------
    _TideProduct
        Declared and parsed header, separate CS and AP records (including
        errors and original tokens), textual (direction, Doodson) pairs,
        required Love-number degrees, and explicitly declared SI density
        or None. Missing optional density and normalisation are represented
        as None in the returned header. Frequency values and astronomical
        phases are not reconstructed.

    Examples
    --------
    >>> from io import BytesIO
    >>> header = [s.split() for s in (
    ...     "product_type ocean_tides", "modelname T",
    ...     "earth_gravity_constant 4e14", "radius 6e6", "max_degree 2",
    ...     "errors no", "norm fully_normalized", "water_density 1030")]
    >>> rows = [s.split() for s in (
    ...     "lovnr 2 0", "ocs 2 1 pro +001.234 1 0",
    ...     "oap 1 0 retro -001.234 0 360")]
    >>> buf = BytesIO()
    >>> result = _tide_consistency(
    ...     header, rows, load_families=("ocs", "oap"),
    ...     water_density=1.03*u.g/u.cm**3, stream=buf, order="canonical")
    >>> result.load_degrees
    (2,)
    >>> result.header["love"]
    {2: 0.0}
    """

    # Materialise once so one-shot iterators can be validated and exported.
    def tokens(rows):
        out = []
        for row in rows:
            if isinstance(row, str | bytes):
                raise ValueError("Expected token sequence")
            out.append(tuple(row))
        return out

    header, body = tokens(declarations), tokens(records)
    # Reuse exact writer validation (including arity, printable ASCII and
    # identity uniqueness) without exposing any bytes to the destination.
    _encode_ocean_tides(header, body, _Discard(), order=order)
    info = _tide_header(header, [row for row in body if row[0] == "lovnr"])
    kw = dict(errors=info["errors"], max_degree=info["degree"])
    cs = _constituent_pairs(
        [(i, row) for i, row in enumerate(body) if row[0] in _CS], **kw
    )
    ap = _amplitude_phase(
        [(i, row) for i, row in enumerate(body) if row[0] in _AP], **kw
    )
    if isinstance(load_families, str | bytes | set | frozenset | dict):
        raise ValueError("Expected explicit ordered load family selection")
    families = tuple(load_families)
    if len(set(families)) != len(families) or any(
        key not in _CS + _AP for key in families
    ):
        raise ValueError("Invalid load family selection")

    active = set()
    for key, row in cs.items():
        if key[0] in families and any((*row["values"], *(row["sigma"] or ()))):
            active.add(key[1])
    for key, row in ap.items():
        if key[0] in families and (
            row["active_phase"] or (row["sigma"] is not None and row["sigma"][0] != 0)
        ):
            active.add(key[1])
    missing = active - info["love"].keys()
    if missing:
        raise ValueError(f"Missing Love numbers at active degrees {sorted(missing)}")

    # The reader supplies ICGEM format defaults, but distinguish them from
    # explicit declarations in this stricter load-readiness preflight.
    density = info["water_density"] if "water_density" in info["declared"] else None
    info["water_density"] = density
    if "norm" not in info["declared"]:
        info["norm"] = None
    if active and (density is None or info["norm"] is None):
        raise ValueError("Active load channels require declared density and norm")
    if water_density is not None:
        if (
            not isinstance(water_density, u.Quantity)
            or np.ma.is_masked(water_density.magnitude)
            or np.asarray(water_density.magnitude).dtype.kind not in "fiu"
        ):
            raise ValueError("Expected a scalar density with units")
        try:
            actual = magnitude_in(water_density, u.kg / u.m**3)
            if getattr(actual, "ndim", 0) != 0:
                raise ValueError("Expected scalar density")
            actual = float(actual)
        except (TypeError, ValueError) as exc:
            raise ValueError("Expected a scalar density with units") from exc
        if (
            not isfinite(actual)
            or actual <= 0
            or density is None
            # Unit conversion can incur a few binary64 rounding steps.
            or not isclose(actual, density.m_as(u.kg / u.m**3), rel_tol=1e-15)
        ):
            raise ValueError("Density conflicts with the explicit header")

    frequencies = tuple(dict.fromkeys(key[3:] for key in (*cs, *ap)))
    _encode_ocean_tides(header, body, stream, order=order)
    return _TideProduct(info, cs, ap, frequencies, tuple(sorted(active)), density)
