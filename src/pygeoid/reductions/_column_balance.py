"""Finite radial mass budgets on a common spherical column."""

from dataclasses import dataclass
from math import fsum, isfinite, pi
from numbers import Real

from thegeodesy import u

from pygeoid.models._model import _label

from ._compensation_layers import _scalar

_DENSITY = u.kg / u.m**3


@dataclass(frozen=True, slots=True)
class _ColumnInterval:
    """One constant-contrast interval measured from a reference sphere.

    Parameters
    ----------
    identity : str
        Distinct layer label.
    lower, upper : pint.Quantity
        Signed radial offsets in length units. The upper offset must
        not be smaller than the lower offset.
    contrast : pint.Quantity
        Signed density contrast in mass per volume; zero is observed
        zero contrast, not an unspecified density.
    """

    identity: str
    lower: u.Quantity
    upper: u.Quantity
    contrast: u.Quantity

    def __post_init__(self):
        _label(self.identity)
        lo = _scalar(self.lower, u.m)
        hi = _scalar(self.upper, u.m)
        rho = _scalar(self.contrast, _DENSITY)
        if hi < lo:
            raise ValueError("Reversed radial interval")
        object.__setattr__(self, "lower", lo * u.m)
        object.__setattr__(self, "upper", hi * u.m)
        object.__setattr__(self, "contrast", rho * _DENSITY)


@dataclass(frozen=True, slots=True)
class _ColumnBalance:
    """Compare spherical and planar masses for two declared intervals.

    Parameters
    ----------
    radius : pint.Quantity
        Positive reference radius in length units.
    solid_angle : float
        Positive common angular support in steradians, at most 4 pi.
    top, root : _ColumnInterval
        Non-overlapping intervals on the same radial column, with root
        at or below top. All contrasts are explicit.
    body, frame, epoch : str
        Shared declared body, radial frame and epoch (or static).

    Notes
    -----
    With offsets l, h from radius R, the mass is
    omega*rho*(h-l)*(R**2 + R*(h+l) + (h*h+h*l+l*l)/3).
    Planar mass instead uses omega*rho*(h-l)*R**2. Factoring
    the difference avoids cancellation of nearly equal cubes.
    The same solid angle and reference area are used for both
    layers. No density, root depth, height datum or gravity is inferred.

    Examples
    --------
    >>> top = _ColumnInterval("top", 0*u.m, 1*u.m, 2*_DENSITY)
    >>> root = _ColumnInterval("root", -2*u.m, 0*u.m, -1*_DENSITY)
    >>> b = _ColumnBalance(10*u.m, 1.0, top, root, "body", "F", "static")
    >>> float(b.planar_residual.m_as(u.kg))
    0.0
    >>> round(float(b.spherical_residual.m_as(u.kg)), 8)
    58.0
    """

    radius: u.Quantity
    solid_angle: float
    top: _ColumnInterval
    root: _ColumnInterval
    body: str
    frame: str
    epoch: str

    def __post_init__(self):
        r = _scalar(self.radius, u.m)
        if isinstance(self.solid_angle, bool) or not isinstance(self.solid_angle, Real):
            raise ValueError("Expected a real solid angle in steradians")
        omega = float(self.solid_angle)
        for label in (self.body, self.frame, self.epoch):
            _label(label)
        if not isinstance(self.top, _ColumnInterval) or not isinstance(
            self.root, _ColumnInterval
        ):
            raise TypeError("Expected declared radial intervals")
        if (
            r <= 0
            or not 0 < omega <= 4 * pi
            or self.top.identity == self.root.identity
            or self.root.lower.m_as(u.m) < -r
            or self.root.upper > self.top.lower
        ):
            raise ValueError("Invalid reference or overlapping column intervals")
        object.__setattr__(self, "radius", r * u.m)
        object.__setattr__(self, "solid_angle", omega)

    def _mass(self, layer, spherical):
        r = self.radius.m_as(u.m)
        lo, hi = layer.lower.m_as(u.m), layer.upper.m_as(u.m)
        rho = layer.contrast.m_as(_DENSITY)
        # Radius factors at the declared bounds avoid cancellation
        # when the interval approaches the centre.
        a, b = r + lo, r + hi
        radial = (a * a + a * b + b * b) / 3 if spherical else r * r
        value = self.solid_angle * rho * (hi - lo) * radial
        if not isfinite(value):
            raise ValueError("Unrepresentable column mass")
        return value

    @property
    def spherical_masses(self):
        """Signed top and root masses, in kg, using radial volume."""
        return tuple(self._mass(layer, True) * u.kg for layer in (self.top, self.root))

    @property
    def planar_masses(self):
        """Signed top and root masses, in kg, at reference area."""
        return tuple(self._mass(layer, False) * u.kg for layer in (self.top, self.root))

    @property
    def spherical_residual(self):
        """Sum of signed spherical masses, in kg."""
        return fsum(x.m_as(u.kg) for x in self.spherical_masses) * u.kg

    @property
    def planar_residual(self):
        """Sum of signed planar masses, in kg."""
        return fsum(x.m_as(u.kg) for x in self.planar_masses) * u.kg
