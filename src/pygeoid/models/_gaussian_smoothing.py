"""Explicit Gaussian degree smoothing, with retained application evidence."""

from dataclasses import dataclass

from thegeodesy import u

from ._gaussian_filter import _gaussian_field_responses
from ._gaussian_width import _gaussian_width


@dataclass(frozen=True, slots=True, kw_only=True)
class GaussianFilter:
    """Declare one Gaussian transfer in the harmonic degree domain.

    Parameters
    ----------
    length : pint.Quantity
        Non-negative scalar angular or surface-distance length.
    definition : str
        '6sigma', 'halftransfer' (wavelength) or 'halfresponse'
        (offset from the response peak).
    identity : str
        Explicit filter identity for the caller-maintained history.
    radius : pint.Quantity, optional
        Positive scalar conversion radius, required for metric length
        and forbidden for angular length. No model radius is inferred.

    Notes
    -----
    ICGEM [#gaussian_width]_ gives the degree transfer as
    T(n) = exp(−(n σ)² / 2), with σ in radians. The declared length
    in radians equals 6σ, π√(2/ln 2)σ or √(2 ln 2)σ for the three
    definitions, respectively. For a distance, divide by the supplied
    radius first. Use ``from_icgem`` for the service parameter spellings.

    References
    ----------
    .. [#gaussian_width] ICGEM, Gaussian Filtering, table of filter length
       definitions and degree transfers. https://icgem.gfz.de/docs/GaussianFilter.pdf

    Examples
    --------
    >>> from thegeodesy import u
    >>> g = GaussianFilter(length=90*u.deg, definition="halftransfer",
    ...                    radius=None, identity="example")
    >>> g.transfer([0, 4]).round(12).tolist()
    [1.0, 0.5]
    """

    length: u.Quantity
    definition: str
    identity: str
    radius: u.Quantity | None = None

    def __post_init__(self):
        if not isinstance(self.identity, str) or not self.identity.strip():
            raise ValueError("Require explicit filter identity")
        if self.radius is not None and not isinstance(self.radius, u.Quantity):
            raise TypeError("Explicit radius units required")
        _gaussian_width(
            [0], self.length, definition=self.definition, radius=self.radius
        )
        # Capture the supplied unit and scalar, rather than retaining a
        # mutable reference to the caller's pint quantity.
        object.__setattr__(
            self, "length", float(self.length.magnitude) * self.length.units
        )
        if self.radius is not None:
            object.__setattr__(
                self, "radius", float(self.radius.magnitude) * self.radius.units
            )

    @classmethod
    def from_icgem(cls, *, length, flength_definition, identity, radius=None):
        """Adapt the ICGEM service's filter length definition to the model.

        The service parameter 'halfitransfer' maps to the mathematical
        definition 'halftransfer'; this spelling is local to the adapter.
        The other tokens are '6sigma' and 'halfresponse'. Length and
        conversion radius must have explicit units as for the constructor.
        """
        if flength_definition not in ("halfitransfer", "6sigma", "halfresponse"):
            raise ValueError("Unknown ICGEM filter length definition")
        return cls(
            length=length,
            definition="halftransfer"
            if flength_definition == "halfitransfer"
            else flength_definition,
            radius=radius,
            identity=identity,
        )

    @property
    def icgem_definition(self):
        """Return the corresponding service parameter spelling."""
        return "halfitransfer" if self.definition == "halftransfer" else self.definition

    @property
    def sigma(self):
        """Angular standard deviation in radians."""
        sigma, _ = _gaussian_width(
            [0], self.length, definition=self.definition, radius=self.radius
        )
        return sigma

    def transfer(self, degrees):
        """Return one dimensionless transfer factor per integer degree."""
        _, weights = _gaussian_width(
            degrees, self.length, definition=self.definition, radius=self.radius
        )
        return weights

    def apply(self, model, *, complete, modes, previous):
        """Apply the transfer once to coefficients and labelled responses.

        Parameters
        ----------
        model : GravityModel
            Original coefficient model, aligned to the desired physical
            conventions.
        complete : bool
            True explicitly confirms complete retained coefficient support.
        modes : mapping of str to Harmonics
            Labelled signed coefficient responses; an empty mapping means
            no explicit modes are supplied.
        previous : tuple of str
            Caller-declared filter history. Must be empty; a previously
            filtered field is not silently filtered again.

        Returns
        -------
        _GaussianFieldResponses
            Original and filtered models, signed filtered modes, degrees
            and transfer factors, length, definition, conversion radius,
            sigma and updated history. Formal and calibrated marginal
            errors are retained separately and scaled by the absolute
            transfer. Absent covariance or errors remain absent.
        """
        if not isinstance(previous, tuple):
            raise ValueError("Expected explicit filter history tuple")
        return _gaussian_field_responses(
            model,
            modes=modes,
            length=self.length,
            definition=self.definition,
            radius=self.radius,
            complete=complete,
            identity=self.identity,
            previous=previous,
        )
